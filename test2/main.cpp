#include <opencv2/core/mat.hpp>
#include <opencv2/features2d.hpp>
#include <vector>
#include <iostream>
#include "feature.hpp"
#include "image_reader.hpp"
#include "feature_matcher.hpp"
#include "matrix_solver.hpp"

using namespace cv;

int main(){
  ImageReader imageReader = ImageReader("test2/temple");
  std::vector<Mat> images = imageReader.readImages();

  // feature matching between 2 images
  // can experiment with parameters later
  Ptr<SIFT> sift = SIFT::create(); 
  Ptr<BFMatcher> bf_matcher = BFMatcher::create();

  //custom feature matching class
  FeatureMatcher<Ptr<SIFT>, Ptr<BFMatcher>> matcher = FeatureMatcher(sift, bf_matcher);
  Features features = matcher.detectFeatures(images);

  //find essential matrices
  std::vector<cv::Mat> fundamental_matrices = MatrixSolver::solveFundamentalMatrices(features);
  return 0;
}
