#ifndef TRACK_HPP
#define TRACK_HPP

#include <opencv2/core/types.hpp>
#include <vector>

struct Observation {
  size_t image_idx;
  int keypoint_idx;
  cv::Point2f point;
};

struct Track {
  size_t id;
  std::vector<Observation> observations;
};

#endif
