#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/geometry/3d.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/hal/interface.h>
#include <vector>
#include "matrix_solver.hpp"
#include "feature.hpp"

std::vector<cv::Mat> MatrixSolver::solveEssentialMatrices(
  Features &features,
  std::vector<cv::Mat>& essential_masks,
  std::vector<cv::Mat>& cameras,
  int f_method, 
  double f_ransacReprojThreshold,
  double f_confidence,
  int f_maxIters
){
  std::vector<cv::Mat> essential_matrices;
  essential_masks.clear();

  for (const ImagePairMatch& image_pair: features.image_pairs){
    cv::Mat essential_mask;
    cv::Mat essential_matrix = cv::findEssentialMat(
      image_pair.points_1,
      image_pair.points_2,
      cameras[image_pair.img_1_idx],
      f_method,
      f_confidence,
      f_ransacReprojThreshold,
      f_maxIters,
      essential_mask
    );

    essential_matrices.push_back(essential_matrix);
    essential_masks.push_back(essential_mask);
  }

  return essential_matrices;
}
