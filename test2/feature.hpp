#ifndef FEATURE_HPP
#define FEATURE_HPP

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <vector>

struct ImagePairMatch{
  size_t img_1_idx;
  size_t img_2_idx;
  std::vector<cv::Point2f> points_1;
  std::vector<cv::Point2f> points_2;
  std::vector<cv::DMatch> matches;
};

struct Features{
  std::vector<std::vector<cv::KeyPoint>> keypoints;
  std::vector<cv::Mat> descriptors;
  std::vector<ImagePairMatch> image_pairs;
};

#endif
