#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/calib3d.hpp>
#include <vector>
#include "matrix_solver.hpp"
#include "feature.hpp"

std::vector<cv::Mat> MatrixSolver::solveFundamentalMatrices(
  Features &features,
  int f_method, 
  double f_ransacReprojThreshold,
  double f_confidence,
  int f_maxIters
){
  std::vector<cv::Mat> fundamental_matrices;
  for (const ImagePairMatch& image_pair: features.image_pairs){
    cv::Mat fundamental_matrix = cv::findFundamentalMat(
      image_pair.points_1,
      image_pair.points_2,
      f_method,
      f_ransacReprojThreshold,
      f_confidence,
      f_maxIters
    );

    fundamental_matrices.push_back(fundamental_matrix);
  }

  return fundamental_matrices;
}
