#include <opencv2/core.hpp>

#include <algorithm>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

#include "track_generator.hpp"
#include "union_find.hpp"
#include "feature.hpp"
#include "observation.hpp"

void TrackGenerator::createGlobalFeatureIndex(Features& features) {

    std::unordered_map<Observation, size_t> obs_to_id;
    std::unordered_map<size_t, Observation> id_to_obs;

    std::vector<size_t> global_image_ids;

    size_t current_feature_index = 0;

    for (size_t i = 0; i < features.keypoints.size(); i++) {

        for (size_t j = 0; j < features.keypoints[i].size(); j++) {

            Observation observation = {i, j};

            obs_to_id[observation] = current_feature_index;
            id_to_obs[current_feature_index] = observation;

            global_image_ids.push_back(i);

            current_feature_index++;
        }
    }

    m_obs_to_id = std::move(obs_to_id);
    m_id_to_obs = std::move(id_to_obs);
    m_global_image_ids = std::move(global_image_ids);
}


std::vector<std::vector<Observation>>
TrackGenerator::generateTracks(
    Features& features,
    const std::vector<cv::Mat>& essential_masks
) {

    if (m_global_image_ids.size() != m_obs_to_id.size()) {
        std::cerr << "Global feature index not initialized\n";
        return {};
    }

    if (essential_masks.size() != features.image_pairs.size()) {
        std::cerr << "Essential mask count does not match image pair count\n";
        return {};
    }

    UnionFind union_find(m_global_image_ids);

    size_t total_matches = 0;
    size_t rejected_outliers = 0;
    size_t rejected_invalid = 0;
    size_t rejected_conflicts = 0;
    size_t accepted_matches = 0;

    struct MatchEdge {
        size_t id1;
        size_t id2;
        float distance;
    };

    std::vector<MatchEdge> edges;

    // --------------------------------------------------
    // STEP 1: Collect geometrically valid pairwise matches.
    // --------------------------------------------------

    for (size_t pair_idx = 0;
         pair_idx < features.image_pairs.size();
         pair_idx++) {

        const ImagePairMatch& image_pair =
            features.image_pairs[pair_idx];

        const cv::Mat& mask = essential_masks[pair_idx];

        if (mask.empty()) {
            std::cerr << "Empty essential mask for pair "
                      << pair_idx << "\n";
            continue;
        }

        if (mask.total() != image_pair.points_1.size() ||
            mask.total() != image_pair.points_2.size() ||
            mask.total() != image_pair.matches.size()) {

            std::cerr << "Correspondence/mask size mismatch for pair "
                      << pair_idx << "\n";

            continue;
        }

        cv::Mat flat_mask = mask.reshape(1, 1);

        for (size_t i = 0; i < image_pair.matches.size(); i++) {

            total_matches++;

            // Only accept essential matrix RANSAC inliers.
            if (flat_mask.at<uchar>(0, static_cast<int>(i)) == 0) {
                rejected_outliers++;
                continue;
            }

            const cv::DMatch& match = image_pair.matches[i];

            if (match.queryIdx < 0 || match.trainIdx < 0) {
                rejected_invalid++;
                continue;
            }

            size_t idx1 = image_pair.img_1_idx;
            size_t idx2 = image_pair.img_2_idx;

            size_t kp1 = static_cast<size_t>(match.queryIdx);
            size_t kp2 = static_cast<size_t>(match.trainIdx);

            if (idx1 >= features.keypoints.size() ||
                idx2 >= features.keypoints.size()) {
                rejected_invalid++;
                continue;
            }

            if (kp1 >= features.keypoints[idx1].size() ||
                kp2 >= features.keypoints[idx2].size()) {
                rejected_invalid++;
                continue;
            }

            // Verify that points_1/points_2 and matches
            // have exactly the same ordering.
            const cv::Point2f& actual1 =
                features.keypoints[idx1][kp1].pt;

            const cv::Point2f& actual2 =
                features.keypoints[idx2][kp2].pt;

            constexpr double POINT_TOLERANCE = 1e-3;

            if (cv::norm(actual1 - image_pair.points_1[i]) >
                    POINT_TOLERANCE ||
                cv::norm(actual2 - image_pair.points_2[i]) >
                    POINT_TOLERANCE) {

                rejected_invalid++;
                continue;
            }

            Observation obs1 = {idx1, kp1};
            Observation obs2 = {idx2, kp2};

            auto it1 = m_obs_to_id.find(obs1);
            auto it2 = m_obs_to_id.find(obs2);

            if (it1 == m_obs_to_id.end() ||
                it2 == m_obs_to_id.end()) {

                rejected_invalid++;
                continue;
            }

            edges.push_back({
                it1->second,
                it2->second,
                match.distance
            });
        }
    }

    // --------------------------------------------------
    // STEP 2: Process stronger descriptor matches first.
    // --------------------------------------------------

    std::stable_sort(
        edges.begin(),
        edges.end(),
        [](const MatchEdge& a, const MatchEdge& b) {
            return a.distance < b.distance;
        }
    );

    // --------------------------------------------------
    // STEP 3: Merge components without duplicate images.
    // --------------------------------------------------

    for (const MatchEdge& edge : edges) {

        if (union_find.unite(edge.id1, edge.id2)) {
            accepted_matches++;
        }
        else {
            rejected_conflicts++;
        }
    }

    // --------------------------------------------------
    // STEP 4: Extract feature tracks.
    // --------------------------------------------------

    std::vector<std::vector<size_t>> groups =
        union_find.getComponents();

    std::vector<std::vector<Observation>> feature_tracks;

    for (const std::vector<size_t>& group : groups) {

        if (group.size() < 2)
            continue;

        std::vector<Observation> track;
        track.reserve(group.size());

        for (size_t global_id : group) {
            track.push_back(m_id_to_obs.at(global_id));
        }

        feature_tracks.push_back(std::move(track));
    }

    // --------------------------------------------------
    // STEP 5: Print statistics.
    // --------------------------------------------------

    std::cout << "\nFeature track generation statistics:\n";

    std::cout << "Total pairwise matches: "
              << total_matches << "\n";

    std::cout << "Rejected RANSAC outliers: "
              << rejected_outliers << "\n";

    std::cout << "Rejected invalid matches: "
              << rejected_invalid << "\n";

    std::cout << "Rejected conflicting merges: "
              << rejected_conflicts << "\n";

    std::cout << "Accepted merges: "
              << accepted_matches << "\n";

    std::cout << "Generated tracks: "
              << feature_tracks.size() << "\n";

    return feature_tracks;
}
