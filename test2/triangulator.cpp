#include <opencv2/core/mat.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/hal/interface.h>
#include <vector>
#include "triangulator.hpp"
#include "feature.hpp"

void Triangulator::recoverPoses(
  std::vector<cv::Mat>& essential_matrices,
  std::vector<cv::Mat>& cameras,
  Features& features
){
  for (size_t i=0; i<essential_matrices.size(); i++){
    cv::Mat rotation, translation;

    cv::recoverPose(
      essential_matrices[i],
      features.image_pairs[i].points_1,
      features.image_pairs[i].points_2,
      cameras[features.image_pairs[i].img_1_idx],
      rotation,
      translation
    );

    rotations.push_back(std::move(rotation));
    translations.push_back(std::move(translation));
  }
}

void Triangulator::computeRelativePoses(){
  rotations_relative.push_back(cv::Mat::eye(3,3, CV_64F));
  translations_relative.push_back(cv::Mat::zeros(3, 1, CV_64F));

  for (int i=0; i<rotations.size(); i++){
    rotations_relative.push_back(rotations[i] * rotations_relative[i]);
    translations_relative.push_back(rotations[i] * translations_relative[i] + translations[i]);
  }
}
