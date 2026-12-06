#ifndef TRACK_HPP
#define TRACK_HPP

#include <opencv2/core/types.hpp>
#include <functional>

struct Observation {
  size_t image_idx;
  size_t keypoint_idx;
  
  //for hashing observations
  bool operator==(const Observation& other) const{
    return image_idx == other.image_idx && keypoint_idx == other.keypoint_idx;
  }
};

//for hashing observations
template<>
struct std::hash<Observation> {
  size_t operator()(const Observation& obs) const {
    size_t h1 = std::hash<size_t>{}(obs.image_idx);
    size_t h2 = std::hash<size_t>{}(obs.keypoint_idx);

    return h1 ^ (h2 << 1);
  }
};

#endif
