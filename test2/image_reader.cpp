#include <opencv2/core/mat.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core/hal/interface.h>
#include <string>
#include <vector>
#include <iostream>
#include <filesystem>
#include <fstream>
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

std::vector<cv::Mat> ImageReader::readCameras(){
  std::vector<cv::Mat> cameras;
  std::string line;

  for (const auto& entry : std::filesystem::directory_iterator{m_dir_path}){
    int i = 0;
    cv::Mat camera_matrix = cv::Mat::zeros(3, 3, CV_64F);

    if(entry.path().extension() != ".camera")
      continue;

    std::ifstream file(entry.path());
    if (!file.is_open()){
      std::cout << "Could not open camera file" << std::endl;
      break;
    }

    for (size_t i=0; i<3; i++){
      for (size_t j=0; j<3; j++){
        file >> camera_matrix.at<double>(i, j);
      }
    }
    cameras.push_back(std::move(camera_matrix));
  }

  return cameras;
}
