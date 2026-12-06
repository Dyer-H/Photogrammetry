#include <opencv2/core.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/hal/interface.h>
#include <vector>
#include <set>
#include <fstream>
#include <cmath>
#include <algorithm>
#include "triangulator.hpp"
#include "feature.hpp"
#include "observation.hpp"

void Triangulator::recoverPoses(
    std::vector<cv::Mat>& essential_matrices,
    std::vector<cv::Mat>& essential_masks,
    std::vector<cv::Mat>& cameras,
    Features& features
) {
    rotations.clear();
    translations.clear();

    initial_pose_mask.release();

    for (size_t i = 0; i < essential_matrices.size(); i++) {

        cv::Mat rotation;
        cv::Mat translation;

        // Start with the essential matrix RANSAC inlier mask.
        cv::Mat mask = essential_masks[i].clone();

        const ImagePairMatch& pair = features.image_pairs[i];

        cv::Mat camera_matrix =
            cameras[pair.img_1_idx];

        int inliers = cv::recoverPose(
            essential_matrices[i],
            pair.points_1,
            pair.points_2,
            camera_matrix,
            rotation,
            translation,
            mask
        );

        // Save the mask AFTER recoverPose.
        // It now contains only correspondences that
        // passed the pose cheirality check.
        if (i == 0) {
            initial_pose_mask = mask.clone();
        }

        rotations.push_back(rotation.clone());
        translations.push_back(translation.clone());

        std::cout
            << "Image pair " << i
            << " | RecoverPose inliers: " << inliers
            << " | Mask inliers: " << cv::countNonZero(mask)
            << "\n";
    }
}

void Triangulator::initializePoses(size_t num_images) {

    if (num_images < 2) {
        std::cerr << "At least two images are required.\n";
        return;
    }

    if (rotations.empty() || translations.empty()) {
        std::cerr << "No recovered camera poses available.\n";
        return;
    }

    if (rotations.size() != translations.size()) {
        std::cerr << "Rotation/translation size mismatch.\n";
        return;
    }

    if (rotations[0].empty() || translations[0].empty()) {
        std::cerr << "Invalid initial camera pose.\n";
        return;
    }

    rotations_global.assign(num_images, cv::Mat());
    translations_global.assign(num_images, cv::Mat());
    registered_global.assign(num_images, false);

    // Camera 0: world coordinate system.
    rotations_global[0] = cv::Mat::eye(3, 3, CV_64F);
    translations_global[0] = cv::Mat::zeros(3, 1, CV_64F);

    registered_global[0] = true;

    // Camera 1: relative pose recovered from essential matrix.
    rotations[0].convertTo(rotations_global[1], CV_64F);
    translations[0].convertTo(translations_global[1], CV_64F);

    rotations_global[1] = rotations_global[1].clone();
    translations_global[1] = translations_global[1].clone();

    if (rotations_global[1].size() != cv::Size(3, 3) ||
        translations_global[1].rows != 3 ||
        translations_global[1].cols != 1) {

        std::cerr << "Invalid initial pose dimensions.\n";
        return;
    }

    registered_global[1] = true;

    std::cout << "Initial camera poses initialized.\n";
    std::cout << "Camera 0: Identity\n";
    std::cout << "Camera 1 rotation:\n"
              << rotations_global[1] << "\n";

    std::cout << "Camera 1 translation:\n"
              << translations_global[1] << "\n";
}

void Triangulator::triangulateInitial(
    Features& features,
    std::vector<std::vector<Observation>>& feature_tracks,
    std::vector<cv::Mat>& cameras
) {

    constexpr size_t IMG1 = 0;
    constexpr size_t IMG2 = 1;

    constexpr double MIN_W = 1e-10;
    constexpr double MAX_REPROJECTION_ERROR = 5.0;

    points_3d.clear();
    points_3d_track_ids.clear();

    if (features.image_pairs.empty() ||
        features.keypoints.size() < 2 ||
        cameras.size() < 2 ||
        !registered_global[0] ||
        !registered_global[1]) {

        std::cerr << "Invalid initial reconstruction configuration.\n";
        return;
    }

    const auto& pair = features.image_pairs[0];

    if (pair.img_1_idx != IMG1 || pair.img_2_idx != IMG2) {
        std::cerr << "Initial image pair is not (0, 1).\n";
        return;
    }

    if (initial_pose_mask.empty()) {
        std::cerr << "Initial recoverPose mask is missing.\n";
        return;
    }

    // Build a set of valid initial matches.
    std::set<std::pair<size_t, size_t>> valid_matches;

    cv::Mat mask = initial_pose_mask.reshape(1, 1);

    if (mask.total() != pair.matches.size()) {
        std::cerr << "Initial pose mask and match count differ.\n";
        return;
    }

    for (size_t i = 0; i < pair.matches.size(); i++) {

        if (mask.at<uchar>(0, static_cast<int>(i)) == 0)
            continue;

        const cv::DMatch& match = pair.matches[i];

        if (match.queryIdx < 0 || match.trainIdx < 0)
            continue;

        valid_matches.insert({
            static_cast<size_t>(match.queryIdx),
            static_cast<size_t>(match.trainIdx)
        });
    }

    // Projection matrices.
    cv::Mat Rt1, Rt2;

    cv::hconcat(
        rotations_global[IMG1],
        translations_global[IMG1],
        Rt1
    );

    cv::hconcat(
        rotations_global[IMG2],
        translations_global[IMG2],
        Rt2
    );

    cv::Mat P1 = cameras[IMG1] * Rt1;
    cv::Mat P2 = cameras[IMG2] * Rt2;

    std::vector<cv::Point2f> points1;
    std::vector<cv::Point2f> points2;

    std::vector<size_t> track_ids;

    // Collect valid correspondences.
    for (size_t track_id = 0;
         track_id < feature_tracks.size();
         track_id++) {

        const auto& track = feature_tracks[track_id];

        const Observation* obs1 = nullptr;
        const Observation* obs2 = nullptr;

        for (const Observation& obs : track) {

            if (obs.image_idx == IMG1)
                obs1 = &obs;

            if (obs.image_idx == IMG2)
                obs2 = &obs;
        }

        if (!obs1 || !obs2)
            continue;

        if (obs1->keypoint_idx >= features.keypoints[IMG1].size() ||
            obs2->keypoint_idx >= features.keypoints[IMG2].size()) {
            continue;
        }

        points1.push_back(
            features.keypoints[IMG1][obs1->keypoint_idx].pt
        );

        points2.push_back(
            features.keypoints[IMG2][obs2->keypoint_idx].pt
        );

        track_ids.push_back(track_id);
    }

    std::cout << "Valid initial correspondences: "
              << points1.size() << "\n";

    if (points1.empty()) {
        std::cerr << "No valid initial correspondences.\n";
        return;
    }

    // Triangulate.
    cv::Mat points4D;

    cv::triangulatePoints(
        P1,
        P2,
        points1,
        points2,
        points4D
    );

    points4D.convertTo(points4D, CV_64F);

    size_t rejected_w = 0;
    size_t rejected_finite = 0;
    size_t rejected_cheirality = 0;
    size_t rejected_reprojection = 0;

    for (int i = 0; i < points4D.cols; i++) {

        double w = points4D.at<double>(3, i);

        if (!std::isfinite(w) || std::abs(w) < MIN_W) {
            rejected_w++;
            continue;
        }

        double x = points4D.at<double>(0, i) / w;
        double y = points4D.at<double>(1, i) / w;
        double z = points4D.at<double>(2, i) / w;

        if (!std::isfinite(x) ||
            !std::isfinite(y) ||
            !std::isfinite(z)) {

            rejected_finite++;
            continue;
        }

        cv::Mat X = (cv::Mat_<double>(3, 1) << x, y, z);

        cv::Mat X1 =
            rotations_global[IMG1] * X +
            translations_global[IMG1];

        cv::Mat X2 =
            rotations_global[IMG2] * X +
            translations_global[IMG2];

        // Cheirality.
        if (X1.at<double>(2) <= 0.0 ||
            X2.at<double>(2) <= 0.0) {

            rejected_cheirality++;
            continue;
        }

        cv::Mat Xh =
            (cv::Mat_<double>(4, 1) << x, y, z, 1.0);

        cv::Mat projected1 = P1 * Xh;
        cv::Mat projected2 = P2 * Xh;

        if (std::abs(projected1.at<double>(2)) < MIN_W ||
            std::abs(projected2.at<double>(2)) < MIN_W) {
            continue;
        }

        cv::Point2d reproj1(
            projected1.at<double>(0) / projected1.at<double>(2),
            projected1.at<double>(1) / projected1.at<double>(2)
        );

        cv::Point2d reproj2(
            projected2.at<double>(0) / projected2.at<double>(2),
            projected2.at<double>(1) / projected2.at<double>(2)
        );

        cv::Point2d observed1(
            points1[i].x,
            points1[i].y
        );

        cv::Point2d observed2(
            points2[i].x,
            points2[i].y
        );

        double error1 = cv::norm(reproj1 - observed1);
        double error2 = cv::norm(reproj2 - observed2);

        if (error1 > MAX_REPROJECTION_ERROR ||
            error2 > MAX_REPROJECTION_ERROR) {

            rejected_reprojection++;
            continue;
        }

        // Store accepted landmark.
        points_3d.emplace_back(x, y, z);
        points_3d_track_ids.push_back(track_ids[i]);
    }

    std::cout << "\nInitial triangulation statistics:\n";
    std::cout << "Input correspondences: "
              << points1.size() << "\n";
    std::cout << "Rejected w: "
              << rejected_w << "\n";
    std::cout << "Rejected finite: "
              << rejected_finite << "\n";
    std::cout << "Rejected cheirality: "
              << rejected_cheirality << "\n";
    std::cout << "Rejected reprojection: "
              << rejected_reprojection << "\n";
    std::cout << "Accepted: "
              << points_3d.size() << "\n";
}

bool Triangulator::hasLandmark(size_t track_id) {
  for (size_t i = 0; i < points_3d_track_ids.size(); i++) {
    if (points_3d_track_ids[i] == track_id)
      return true;
  }
  return false;
}

Correspondences2D3D Triangulator::build2D3DCorrespondences(
  size_t image_idx,
  Features& features,
  const std::vector<std::vector<Observation>>& feature_tracks
){
  Correspondences2D3D correspondences;

  if (image_idx >= features.keypoints.size())
    return correspondences;

  for (size_t track_id = 0;
      track_id < feature_tracks.size();
      track_id++) {

    // Only use tracks that already have a 3D point.
    auto landmark_it = std::find(
        points_3d_track_ids.begin(),
        points_3d_track_ids.end(),
        track_id
        );

    if (landmark_it == points_3d_track_ids.end())
      continue;

    // Retrieve corresponding 3D point.
    size_t landmark_idx =
      std::distance(points_3d_track_ids.begin(), landmark_it);

    const cv::Point3d& point = points_3d[landmark_idx];

    // Find observation in the requested image.
    const Observation* observation = nullptr;

    for (const Observation& obs : feature_tracks[track_id]) {

      if (obs.image_idx == image_idx) {
        observation = &obs;
        break;
      }
    }

    if (!observation)
      continue;

    if (observation->keypoint_idx >=
        features.keypoints[image_idx].size()) {
      continue;
    }

    const cv::Point2f& keypoint =
      features.keypoints[image_idx][observation->keypoint_idx].pt;

    correspondences.points_3d.emplace_back(
        point.x,
        point.y,
        point.z
        );

    correspondences.points_2d.push_back(keypoint);
    correspondences.track_ids.push_back(track_id);
  }

  return correspondences;
}

bool Triangulator::registerCamera(
  size_t image_idx,
  Features& features,
  const std::vector<std::vector<Observation>>& feature_tracks,
  const std::vector<cv::Mat>& cameras
){
  if (image_idx >= cameras.size())
    return false;

  Correspondences2D3D correspondences = build2D3DCorrespondences(
      image_idx,
      features,
      feature_tracks
    );

  if (correspondences.points_3d.size() < 10) {
    std::cerr << "Not enough 2D-3D correspondences for image "
      << image_idx << "\n";
    return false;
  }

  cv::Mat rvec, tvec, inliers;

  bool success = cv::solvePnPRansac(
    correspondences.points_3d,
    correspondences.points_2d,
    cameras[image_idx],
    cv::Mat(),
    rvec,
    tvec,
    false,
    200,
    4.0,
    0.99,
    inliers,
    cv::SOLVEPNP_EPNP
  );

  if (!success || inliers.rows < 10) {
    std::cerr << "PnP failed for image "
      << image_idx << "\n";
    return false;
  }

  // Refine pose using only RANSAC inliers.
  std::vector<cv::Point3f> inlier_points_3d;
  std::vector<cv::Point2f> inlier_points_2d;

  for (int i = 0; i < inliers.rows; i++) {

    int idx = inliers.at<int>(i, 0);

    inlier_points_3d.push_back(correspondences.points_3d[idx]);
    inlier_points_2d.push_back(correspondences.points_2d[idx]);
  }

  cv::solvePnP(
    inlier_points_3d,
    inlier_points_2d,
    cameras[image_idx],
    cv::Mat(),
    rvec,
    tvec,
    true,
    cv::SOLVEPNP_ITERATIVE
  );

  // Convert rotation vector to rotation matrix.
  cv::Mat R;
  cv::Rodrigues(rvec, R);

  // Store global camera pose.
  rotations_global[image_idx] = R.clone();
  translations_global[image_idx] = tvec.clone();

  registered_global[image_idx] = true;

  return true;
}


void Triangulator::triangulateNewLandmarks(
    size_t image_idx,
    Features& features,
    const std::vector<std::vector<Observation>>& feature_tracks,
    const std::vector<cv::Mat>& cameras
) {
    constexpr double MIN_ANGLE_DEGREES = 0.5;
    constexpr double MAX_REPROJECTION_ERROR = 5.0;
    constexpr double MIN_W = 1e-10;

    if (image_idx >= cameras.size())
        return;

    // Store observations from registered cameras.
    struct CameraObservation {
        size_t image_idx;
        cv::Point2f point;
    };

    size_t added_landmarks = 0;

    for (size_t track_id = 0;
         track_id < feature_tracks.size();
         track_id++) {

        // Don't triangulate an existing landmark again.
        if (hasLandmark(track_id))
            continue;

        std::vector<CameraObservation> observations;

        // Collect observations from registered cameras.
        for (const Observation& obs : feature_tracks[track_id]) {

            if (obs.image_idx >= registered_global.size())
                continue;

            if (!registered_global[obs.image_idx])
                continue;

            if (obs.image_idx >= features.keypoints.size())
                continue;

            if (obs.keypoint_idx >=
                features.keypoints[obs.image_idx].size()) {
                continue;
            }

            observations.push_back({
                obs.image_idx,
                features.keypoints[obs.image_idx][obs.keypoint_idx].pt
            });
        }

        if (observations.size() < 2)
            continue;

        // Select the observation pair with the largest
        // angle between their viewing directions.
        double best_angle = 0.0;

        int best_i = -1;
        int best_j = -1;

        for (size_t i = 0; i < observations.size(); i++) {

            for (size_t j = i + 1; j < observations.size(); j++) {

                size_t idx1 = observations[i].image_idx;
                size_t idx2 = observations[j].image_idx;

                // Camera centers in world coordinates.
                cv::Mat C1 =
                    -rotations_global[idx1].t() *
                    translations_global[idx1];

                cv::Mat C2 =
                    -rotations_global[idx2].t() *
                    translations_global[idx2];

                // Convert pixel observations to normalized
                // camera-coordinate viewing directions.
                cv::Mat K1_inv = cameras[idx1].inv();
                cv::Mat K2_inv = cameras[idx2].inv();

                cv::Mat p1 = cv::Mat(3, 1, CV_64F, {
                  observations[i].point.x,
                  observations[i].point.y,
                  1.0,
                });

                cv::Mat p2 = cv::Mat(3, 1, CV_64F, {
                  observations[j].point.x,
                  observations[j].point.y,
                  1.0,
                });

                cv::Mat d1 = rotations_global[idx1].t() * K1_inv * p1;
                cv::Mat d2 = rotations_global[idx2].t() * K2_inv * p2;

                double n1 = cv::norm(d1);
                double n2 = cv::norm(d2);

                if (n1 < MIN_W || n2 < MIN_W)
                    continue;

                d1 /= n1;
                d2 /= n2;

                double cos_angle = d1.dot(d2);
                cos_angle = std::clamp(cos_angle, -1.0, 1.0);

                double angle =
                    std::acos(cos_angle) * 180.0 / CV_PI;

                if (angle > best_angle) {
                    best_angle = angle;
                    best_i = static_cast<int>(i);
                    best_j = static_cast<int>(j);
                }
            }
        }

        if (best_i < 0 || best_angle < MIN_ANGLE_DEGREES)
            continue;

        const CameraObservation& obs1 = observations[best_i];
        const CameraObservation& obs2 = observations[best_j];

        size_t idx1 = obs1.image_idx;
        size_t idx2 = obs2.image_idx;

        // Construct projection matrices.
        cv::Mat Rt1, Rt2;

        cv::hconcat(
            rotations_global[idx1],
            translations_global[idx1],
            Rt1
        );

        cv::hconcat(
            rotations_global[idx2],
            translations_global[idx2],
            Rt2
        );

        cv::Mat P1 = cameras[idx1] * Rt1;
        cv::Mat P2 = cameras[idx2] * Rt2;

        std::vector<cv::Point2f> points1 = {obs1.point};
        std::vector<cv::Point2f> points2 = {obs2.point};

        // Triangulate.
        cv::Mat points4D;

        cv::triangulatePoints(
            P1,
            P2,
            points1,
            points2,
            points4D
        );

        points4D.convertTo(points4D, CV_64F);

        double w = points4D.at<double>(3, 0);

        if (!std::isfinite(w) || std::abs(w) < MIN_W)
            continue;

        double x = points4D.at<double>(0, 0) / w;
        double y = points4D.at<double>(1, 0) / w;
        double z = points4D.at<double>(2, 0) / w;

        if (!std::isfinite(x) ||
            !std::isfinite(y) ||
            !std::isfinite(z)) {
            continue;
        }

        cv::Mat X = cv::Mat(3, 1, CV_64F, {x, y, z});

        // Cheirality check.
        cv::Mat X1 =
            rotations_global[idx1] * X +
            translations_global[idx1];

        cv::Mat X2 =
            rotations_global[idx2] * X +
            translations_global[idx2];

        if (X1.at<double>(2) <= 0.0 ||
            X2.at<double>(2) <= 0.0) {
            continue;
        }

        // Reprojection check.
        cv::Mat Xh = cv::Mat(4, 1, CV_64F, {x, y, z, 1.0});

        cv::Mat projected1 = P1 * Xh;
        cv::Mat projected2 = P2 * Xh;

        if (std::abs(projected1.at<double>(2)) < MIN_W ||
            std::abs(projected2.at<double>(2)) < MIN_W) {
            continue;
        }

        cv::Point2d reproj1(
            projected1.at<double>(0) / projected1.at<double>(2),
            projected1.at<double>(1) / projected1.at<double>(2)
        );

        cv::Point2d reproj2(
            projected2.at<double>(0) / projected2.at<double>(2),
            projected2.at<double>(1) / projected2.at<double>(2)
        );

        double error1 = cv::norm(reproj1 - cv::Point2d(obs1.point.x, obs1.point.y));

        double error2 = cv::norm(reproj2 - cv::Point2d(obs2.point.x, obs2.point.y));

        if (error1 > MAX_REPROJECTION_ERROR ||
            error2 > MAX_REPROJECTION_ERROR) {
            continue;
        }

        // Accept landmark.
        points_3d.emplace_back(x, y, z);
        points_3d_track_ids.push_back(track_id);

        added_landmarks++;
    }
}


void Triangulator::reconstructIncremental(
    Features& features,
    const std::vector<std::vector<Observation>>& feature_tracks,
    const std::vector<cv::Mat>& cameras
) {
    const size_t num_images = features.keypoints.size();

    if (num_images < 2 || cameras.size() < num_images) {
        std::cerr << "Not enough images or camera matrices\n";
        return;
    }

    if (rotations_global.size() != num_images ||
        translations_global.size() != num_images ||
        registered_global.size() != num_images) {

        std::cerr << "Initialize poses before reconstruction\n";
        return;
    }

    // Initial reconstruction should already have been performed.
    if (!registered_global[0] || !registered_global[1]) {
        std::cerr << "Initial camera pair is not registered\n";
        return;
    }

    if (points_3d.empty()) {
        std::cerr << "No initial landmarks available\n";
        return;
    }

    for (size_t image_idx = 2;
         image_idx < num_images;
         image_idx++) {

        std::cout
            << "\nProcessing image "
            << image_idx << "\n";

        // Step 1: Register the new camera.
        bool registered = registerCamera(
            image_idx,
            features,
            feature_tracks,
            cameras
        );

        if (!registered) {
            std::cerr
                << "Could not register image "
                << image_idx << "\n";
            continue;
        }

        // Step 2: Triangulate new landmarks.
        triangulateNewLandmarks(
            image_idx,
            features,
            feature_tracks,
            cameras
        );
    }
    size_t registered_count = 0;

    for (bool registered : registered_global) {
        if (registered)
            registered_count++;
    }
}


void Triangulator::exportPointCloud(const std::string& filename){
    std::ofstream file(filename);

    if (!file.is_open()) {
        std::cerr << "Could not open output file\n";
        return;
    }

    file << "ply\n";
    file << "format ascii 1.0\n";
    file << "element vertex " << points_3d.size() << "\n";
    file << "property double x\n";
    file << "property double y\n";
    file << "property double z\n";
    file << "property uchar red\n";
    file << "property uchar green\n";
    file << "property uchar blue\n";
    file << "end_header\n";

    for (const auto& point : points_3d) {
        file << point.x << " "
             << point.y << " "
             << point.z << " "
             << 50 << " "
             << 150 << " "
             << 255 << "\n";
    }

    file.close();
}
