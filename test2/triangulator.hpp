#ifndef TRIANGULATOR_HPP
#define TRIANGULATOR_HPP

#include <opencv2/core/mat.hpp>
#include <vector>
#include "feature.hpp"
#include "observation.hpp"

struct Correspondences2D3D {
  std::vector<cv::Point3f> points_3d;
  std::vector<cv::Point2f> points_2d;
  std::vector<size_t> track_ids;
};


class Triangulator{
  public:
    static void recoverPoses(
      std::vector<cv::Mat>& essential_matrices,
      std::vector<cv::Mat>& essential_masks,
      std::vector<cv::Mat>& cameras,
      Features& features
    );
    static void initializePoses(size_t num_images);
    //below gets hairy
    static void triangulateInitial(
      Features& features,
      std::vector<std::vector<Observation>>& feature_tracks,
      std::vector<cv::Mat>& cameras
    );
    static bool hasLandmark(size_t track_id);
    static Correspondences2D3D build2D3DCorrespondences(
      size_t image_idx,
      Features& features,
      const std::vector<std::vector<Observation>>& feature_tracks
    );
    static bool registerCamera(
      size_t image_idx, 
      Features& features,
      const std::vector<std::vector<Observation>>& feature_tracks,
      const std::vector<cv::Mat>& cameras
    );
    static void triangulateNewLandmarks(
      size_t image_idx,
      Features& features,
      const std::vector<std::vector<Observation>>& feature_tracks,
      const std::vector<cv::Mat>& cameras
    );
    static void reconstructIncremental(
      Features& features,
      const std::vector<std::vector<Observation>>& feature_tracsk,
      const std::vector<cv::Mat>& cameras
    );
    static void exportPointCloud(const std::string& filename);

  private:
    static inline std::vector<cv::Mat> rotations;
    static inline std::vector<cv::Mat> translations;
    static inline cv::Mat initial_pose_mask;

    static inline std::vector<cv::Mat> rotations_global;
    static inline std::vector<cv::Mat> translations_global;
    static inline std::vector<bool> registered_global;

    static inline std::vector<cv::Point3d> points_3d;
    static inline std::vector<size_t> points_3d_track_ids;
};

#endif
