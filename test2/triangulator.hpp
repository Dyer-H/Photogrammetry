#ifndef TRIANGULATOR_HPP
#define TRIANGULATOR_HPP

#include <opencv2/core/mat.hpp>
#include <vector>
#include "feature.hpp"

class Triangulator{
  public:
    static void recoverPoses(
      std::vector<cv::Mat>& essential_matrices,
      std::vector<cv::Mat>& cameras,
      Features& features
    );
    //should only be called after above
    static void computeRelativePoses();

  private:
    static inline std::vector<cv::Mat> rotations;
    static inline std::vector<cv::Mat> translations;
    static inline std::vector<cv::Mat> rotations_relative;
    static inline std::vector<cv::Mat> translations_relative;
};

#endif
