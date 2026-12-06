#ifndef FEATURE_MATCHER_HPP
#define FEATURE_MATCHER_HPP

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <utility>
#include <vector>
#include "feature.hpp" // Where feature struct is defined

const float LOWES_RATIO = 0.75f;

template <typename T, typename U>
class FeatureMatcher{
  public:
    FeatureMatcher(T matcher, U matching_algorithm);
    Features detectFeatures(std::vector<cv::Mat>& images);

  private:
    T m_matcher;
    U m_matching_algorithm;
};


//IMPLEMENTATION:
template <typename T, typename U>
FeatureMatcher<T, U>::FeatureMatcher(T matcher, U matching_algorithm){
  m_matcher = std::move(matcher);
  m_matching_algorithm = std::move(matching_algorithm);
}

template <typename T, typename U>
Features FeatureMatcher<T, U>::detectFeatures(std::vector<cv::Mat>& images){
  std::vector<std::vector<cv::KeyPoint>> keypoints;
  std::vector<cv::Mat> descriptors;
  std::vector<ImagePairMatch> image_pairs;

  for(cv::Mat& image: images){
    std::vector<cv::KeyPoint> keypoints_curr;
    cv::Mat descriptors_curr;

    m_matcher->detect(image, keypoints_curr);
    m_matcher->compute(image, keypoints_curr, descriptors_curr);

    keypoints.push_back(std::move(keypoints_curr));
    descriptors.push_back(std::move(descriptors_curr));
  }

  for(size_t i=0; i<descriptors.size() - 1; i++){
    for(size_t j=i+1; j<descriptors.size(); j++){
      std::vector<std::vector<cv::DMatch>> all_matches;
      std::vector<cv::DMatch> good_matches;
      std::vector<cv::Point2f> points_1, points_2;

      m_matching_algorithm->knnMatch(
        descriptors[i],
        descriptors[j],
        all_matches,
        2
      );

      // Lowe's Ratio Test to filter good matches
      for(const std::vector<cv::DMatch>& curr_matches: all_matches){
        if(curr_matches.size() < 2)
          continue;

        const cv::DMatch& first  = curr_matches[0];
        const cv::DMatch& second = curr_matches[1];

        if (first.distance < LOWES_RATIO * second.distance)
          good_matches.push_back(first);

      }
      
      for (const cv::DMatch& match: good_matches){
          points_1.push_back(keypoints[i][match.queryIdx].pt);
          points_2.push_back(keypoints[j][match.trainIdx].pt);
      }

      ImagePairMatch image_pair = {
        i,
        j,
        std::move(points_1),
        std::move(points_2),
        std::move(good_matches)
      };
      image_pairs.push_back(std::move(image_pair));
    }
  }

  Features features = {
    std::move(keypoints),
    std::move(descriptors),
    std::move(image_pairs)
  };

  return features;
}

#endif
