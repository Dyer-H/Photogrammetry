#ifndef MATRIX_SOLVER_HPP
#define MATRIX_SOLVER_HPP

#include <opencv2/core/mat.hpp>
#include <opencv2/calib3d.hpp>
#include <vector>
#include <array>
#include <tuple>
#include "feature.hpp"

class MatrixSolver{
  public:
    static std::vector<cv::Mat> solveFundamentalMatrices(
      Features& features,
      int f_method = cv::FM_RANSAC,
      // controls how strict matches need to be (higher is less strict) (ONLY FOR RANSAC)
      double f_ransacReprojThreshold = 1.0, 
      //controls how confident the fundamental matrix needs to be (ONLY FOR RANSAC AND LMEDS)
      double f_confidence = 0.99,
      int f_maxIters = 500
    );
    static std::vector<cv::Mat> solveEssentialMatrices(
      Features& features,
      std::vector<cv::Mat>& fundamental_matrices,
      std::vector<cv::Mat>& cameras
    );
};

#endif
