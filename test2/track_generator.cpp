#include <opencv2/core/types.hpp>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include "feature.hpp"
#include "track.hpp"
#include "disjoint_set.hpp"
#include "track_generator.hpp"

std::vector<Track> TrackGenerator::generateTrack(Features &features){
  std::vector<size_t> offsets;
  offsets.push_back(0);
  for (size_t i=0; i<features.keypoints.size(); i++)
    offsets.push_back(offsets[i] + features.keypoints[i].size());

  size_t total_keypoints = offsets[features.keypoints.size()];
  DisjointSet dsu(total_keypoints);

  for (const ImagePairMatch& image_pair: features.image_pairs){
    for (size_t i=0; i<image_pair.matches.size(); i++){
      size_t id_1 = offsets[image_pair.img_1_idx] + image_pair.[i];
      size_t id_2 = offsets[image_pair.img_1_idx] + image_pair.points_1[i];
    }
  }
}
