#include <opencv2/core/types.hpp>
#include <unordered_map>
#include <unordered_set>
#include "feature.hpp"
#include "observation.hpp"
#include "track_generator.hpp"
#include "union_find.hpp"

void TrackGenerator::createGlobalFeatureIndex(Features& features){
  std::unordered_map<Observation, size_t> obs_to_id;
  std::unordered_map<size_t, Observation> id_to_obs;

  size_t current_feature_index = 0;
  for (size_t i=0; i<features.keypoints.size(); i++){
    for (size_t j=0; j<features.keypoints[i].size(); j++){
      Observation observation = {i, j};
      obs_to_id[observation] = current_feature_index;
      id_to_obs[current_feature_index] = observation;
      current_feature_index++;
    }
  }

  m_obs_to_id = std::move(obs_to_id);
  m_id_to_obs = std::move(id_to_obs);
}

//helper function
bool validateTrack(std::vector<Observation>& track){
  std::unordered_set<size_t> image_indices;
  for (const Observation& observation: track){
    auto result = image_indices.insert(observation.image_idx);
    if (!result.second){
      return false;
    }
  }
  return true;
}

std::vector<std::vector<Observation>> TrackGenerator::generateTracks(Features &features){
  UnionFind union_find(m_obs_to_id.size());
  std::vector<std::vector<Observation>> feature_tracks;

  for (const ImagePairMatch& image_pair: features.image_pairs){
    for (const cv::DMatch& match: image_pair.matches){
      Observation observation_1 = {
        image_pair.img_1_idx,
        static_cast<size_t>(match.queryIdx),
      };
      Observation observation_2 = {
        image_pair.img_2_idx,
        static_cast<size_t>(match.trainIdx),
      };

      size_t global_id_1 = m_obs_to_id.at(observation_1);
      size_t global_id_2 = m_obs_to_id.at(observation_2);

      union_find.unite(global_id_1, global_id_2);
    }
  }
  std::vector<std::vector<size_t>> groups = union_find.getComponents();
  for (const std::vector<size_t>& group: groups){
    if (group.size() < 2)
      continue;
    std::vector<Observation> feature_track;
    for (const size_t& global_id: group){
      feature_track.push_back(m_id_to_obs.at(global_id));
    }
    if (validateTrack(feature_track)){
      feature_tracks.push_back(std::move(feature_track));
    }
  }

  return feature_tracks;
}
