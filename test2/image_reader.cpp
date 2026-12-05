#include <opencv2/core/mat.hpp>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>
#include <filesystem>
#include "image_reader.hpp"

ImageReader::ImageReader(std::string dir_path){
  m_dir_path = dir_path;
}

std::vector<cv::Mat> ImageReader::readImages(){
  std::vector<cv::Mat> images;

  for (const auto& entry : std::filesystem::directory_iterator{m_dir_path}){
    if(entry.path().extension() != ".png")
      continue;
    cv::Mat image = cv::imread(entry.path().string());
    images.push_back(image);
  }

  return images;
}
