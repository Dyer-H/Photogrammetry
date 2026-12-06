#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/hal/interface.h>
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

std::vector<cv::Mat> MatrixSolver::solveEssentialMatrices(
  Features& features,
  std::vector<cv::Mat>& fundamental_matrices,
  std::vector<cv::Mat>& cameras
){
  std::vector<cv::Mat> essential_matrices;
  for (size_t i=0; i<features.image_pairs.size(); i++){
    cv::Mat essential_matrix_temp = cameras[features.image_pairs[i].img_1_idx].t() * fundamental_matrices[i] * cameras[features.image_pairs[i].img_2_idx];
    cv::SVD svd(essential_matrix_temp, cv::SVD::FULL_UV);

    double temp = (svd.w.at<double>(0) + svd.w.at<double>(1)) / 2.0;
    cv::Mat decomp = cv::Mat::zeros(3, 3, CV_64F);

    decomp.at<double>(0, 0) = temp;
    decomp.at<double>(1, 1) = temp;

    cv::Mat essential_matrix = svd.u * decomp * svd.vt;
    essential_matrices.push_back(std::move(essential_matrix));
  }

  return essential_matrices;
}
