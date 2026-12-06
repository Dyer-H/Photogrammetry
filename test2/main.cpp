#include <opencv2/core/mat.hpp>
#include <opencv2/features2d.hpp>
#include <vector>
#include <iostream>
#include "feature.hpp"
#include "image_reader.hpp"
#include "feature_matcher.hpp"
#include "matrix_solver.hpp"
#include "triangulator.hpp"
#include "observation.hpp"
#include "track_generator.hpp"

using namespace cv;

int main(){
  ImageReader imageReader  = ImageReader("test2/fountain");
  std::vector<Mat> images  = imageReader.readImages();
  std::vector<Mat> cameras = imageReader.readCameras();

  // feature matching between 2 images
  // can experiment with parameters later
  Ptr<SIFT> sift            = SIFT::create(); 
  Ptr<BFMatcher> bf_matcher = BFMatcher::create();

  //custom feature matching class
  FeatureMatcher<Ptr<SIFT>, Ptr<BFMatcher>> matcher = FeatureMatcher(sift, bf_matcher);
  Features features = matcher.detectFeatures(images);

  //find essential matrices
  std::vector<cv::Mat> essential_masks;
  std::vector<cv::Mat> essential_matrices = MatrixSolver::solveEssentialMatrices(features, essential_masks, cameras);

  //generate feature tracks (necessary for bundle adjustment)
  TrackGenerator::createGlobalFeatureIndex(features);
  std::vector<std::vector<Observation>> feature_tracks = TrackGenerator::generateTracks(features, essential_masks);
  
  //triangulate coordinates
  Triangulator::recoverPoses(essential_matrices, essential_masks, cameras, features);
  Triangulator::initializePoses(images.size());
  Triangulator::triangulateInitial(features, feature_tracks, cameras);
  Triangulator::reconstructIncremental(features, feature_tracks, cameras);

  Triangulator::exportPointCloud("fountain.ply");

  return 0;
}
