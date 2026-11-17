// =============================================================================
// sfm_reference.cpp  -  EXAMPLE CODE (not a finished project, not tested)
//
// Purpose: show which OpenCV functions each stage uses, and how the output of
// one stage becomes the input of the next. Everything we will build ourselves
// is marked  "OUR WORK:"  and every shortcut is marked  "SIMPLIFICATION:".
//
// Dataset assumed: Middlebury TempleRing (images + templeR_par.txt)
//   each line of the par file: imgname k11..k33 r11..r33 t1 t2 t3
//
// Stages
//   1. Import data           cv::imread                      -> images, K
//   2. Feature matching      SIFT, BFMatcher::knnMatch        -> matched points
//   3. Two-view geometry     findEssentialMat, recoverPose    -> R, t of camera 2
//   4. Triangulation         triangulatePoints                -> 3D points
//   5. Growing the model     solvePnPRansac, Rodrigues        -> R, t of camera 3, 4, ...
//   6-7. Dense + mesh        (not OpenCV - COLMAP)            -> uses our cameras/points
// =============================================================================

#include <opencv2/opencv.hpp>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

// Everything we know about one photo as it moves through the pipeline.
struct Frame {
    cv::Mat image;                       // Stage 1
    std::vector<cv::KeyPoint> keypoints; // Stage 2
    cv::Mat descriptors;                 // Stage 2 (one row per keypoint)
    cv::Mat R, t;                        // Stage 3 / 5 (world -> camera)
    cv::Mat P;                           // P = K * [R | t]  (used by Stage 4)
    std::map<int, int> kpToPoint;        // keypoint index -> index in the 3D cloud
};

// -----------------------------------------------------------------------------
// STAGE 1 - Import data
//   In:  path to the par file
//   Out: images (in Frame) + K
// -----------------------------------------------------------------------------
void loadDataset(const std::string& parPath, std::vector<Frame>& frames, cv::Mat& K) {
    std::string folder = parPath.substr(0, parPath.find_last_of("/\\") + 1);
    std::ifstream file(parPath);
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream ss(line);
        std::string name;
        double v[21];
        ss >> name;
        int count = 0;
        while (count < 21 && ss >> v[count]) ++count;
        if (count != 21) continue;            // skips the first line (image count)

        Frame f;
        f.image = cv::imread(folder + name);  // OpenCV loads BGR
        frames.push_back(f);
        if (K.empty()) K = cv::Mat(3, 3, CV_64F, v).clone();  // first 9 numbers = K
        // SIMPLIFICATION: we ignore the dataset's true R, t (v[9..20]).
        // OUR WORK: keep them to grade our results against ground truth.
    }
}

// -----------------------------------------------------------------------------
// STAGE 2 - Feature matching
//   In:  two Frames (images)
//   Out: keypoints + descriptors (stored in each Frame), list of matches
// -----------------------------------------------------------------------------
void detectFeatures(Frame& f) {
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create();
    cv::Mat gray;
    cv::cvtColor(f.image, gray, cv::COLOR_BGR2GRAY);
    sift->detectAndCompute(gray, cv::noArray(), f.keypoints, f.descriptors);
}

std::vector<cv::DMatch> matchFeatures(const Frame& a, const Frame& b) {
    cv::BFMatcher matcher(cv::NORM_L2);           // NORM_L2 because SIFT
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(a.descriptors, b.descriptors, knn, 2);

    // OUR WORK: Lowe's ratio test - OpenCV has no function for this.
    std::vector<cv::DMatch> good;
    for (const auto& m : knn)
        if (m.size() == 2 && m[0].distance < 0.8f * m[1].distance)
            good.push_back(m[0]);
    return good;   // m.queryIdx = keypoint in a,  m.trainIdx = keypoint in b
}

// Turn matches into two lists of pixel positions (needed by Stages 3 and 4).
void matchesToPoints(const Frame& a, const Frame& b, const std::vector<cv::DMatch>& matches,
                     std::vector<cv::Point2f>& ptsA, std::vector<cv::Point2f>& ptsB) {
    ptsA.clear(); ptsB.clear();
    for (const auto& m : matches) {
        ptsA.push_back(a.keypoints[m.queryIdx].pt);
        ptsB.push_back(b.keypoints[m.trainIdx].pt);
    }
}

// Build P = K * [R | t] for a frame that has a pose.
void computeP(Frame& f, const cv::Mat& K) {
    cv::Mat Rt;
    cv::hconcat(f.R, f.t, Rt);   // 3x4
    f.P = K * Rt;
}

// -----------------------------------------------------------------------------
// STAGE 4 - Triangulation
//   In:  two Frames with P, their matched points, which matches to use
//   Out: new 3D points added to the cloud, linked to keypoints in both frames
// -----------------------------------------------------------------------------
void triangulate(Frame& a, Frame& b, const std::vector<cv::DMatch>& matches,
                 std::vector<cv::Point3d>& cloud) {
    if (matches.empty()) return;
    std::vector<cv::Point2f> ptsA, ptsB;
    matchesToPoints(a, b, matches, ptsA, ptsB);

    cv::Mat points4D;                                      // 4 x N, homogeneous
    cv::triangulatePoints(a.P, b.P, ptsA, ptsB, points4D);
    points4D.convertTo(points4D, CV_64F);

    for (int i = 0; i < points4D.cols; ++i) {
        double w = points4D.at<double>(3, i);              // divide by W
        cv::Point3d X(points4D.at<double>(0, i) / w,
                      points4D.at<double>(1, i) / w,
                      points4D.at<double>(2, i) / w);
        // SIMPLIFICATION: no filtering. OUR WORK: drop points behind a camera,
        // with large reprojection error, or seen at a tiny angle.
        int id = (int)cloud.size();
        cloud.push_back(X);
        a.kpToPoint[matches[i].queryIdx] = id;
        b.kpToPoint[matches[i].trainIdx] = id;
    }
}

// -----------------------------------------------------------------------------
// Write the cloud as a PLY file (open in MeshLab / CloudCompare / our viewer)
// -----------------------------------------------------------------------------
void writePly(const std::string& path, const std::vector<cv::Point3d>& cloud) {
    std::ofstream f(path);
    f << "ply\nformat ascii 1.0\nelement vertex " << cloud.size()
      << "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
    for (const auto& p : cloud) f << p.x << " " << p.y << " " << p.z << "\n";
}

// =============================================================================
int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Usage: sfm_reference <templeR_par.txt>\n"; return 1; }

    // ---------------- STAGE 1: import data ----------------
    std::vector<Frame> frames;
    cv::Mat K;
    loadDataset(argv[1], frames, K);
    std::cout << "Stage 1: " << frames.size() << " images\nK =\n" << K << "\n";

    // ---------------- STAGE 2: features (all images) ----------------
    for (auto& f : frames) detectFeatures(f);
    // SIMPLIFICATION: we only ever match an image with the one right before it
    // (works because TempleRing is an ordered ring). OUR WORK: decide which
    // pairs to match and link matches across many images ("tracks").

    // ---------------- STAGE 3: two-view geometry (images 0 and 1) ----------------
    // SIMPLIFICATION: starting pair = first two images.
    // OUR WORK: choose a good starting pair (many matches, good angle).
    std::vector<cv::DMatch> matches01 = matchFeatures(frames[0], frames[1]);
    std::vector<cv::Point2f> pts0, pts1;
    matchesToPoints(frames[0], frames[1], matches01, pts0, pts1);

    cv::Mat inlierMask;
    cv::Mat E = cv::findEssentialMat(pts0, pts1, K, cv::RANSAC, 0.999, 1.0, 1000, inlierMask);
    cv::Mat R, t;
    cv::recoverPose(E, pts0, pts1, K, R, t, inlierMask);   // picks 1 of 4 solutions

    frames[0].R = cv::Mat::eye(3, 3, CV_64F);              // camera 0 = world origin
    frames[0].t = cv::Mat::zeros(3, 1, CV_64F);
    frames[1].R = R;
    frames[1].t = t;                                       // direction only (scale unknown)
    computeP(frames[0], K);
    computeP(frames[1], K);

    // Keep only the matches RANSAC accepted.
    std::vector<cv::DMatch> inliers01;
    for (int i = 0; i < (int)matches01.size(); ++i)
        if (inlierMask.at<uchar>(i)) inliers01.push_back(matches01[i]);
    std::cout << "Stage 3: " << inliers01.size() << " of " << matches01.size()
              << " matches fit E\n";

    // ---------------- STAGE 4: triangulation ----------------
    std::vector<cv::Point3d> cloud;
    triangulate(frames[0], frames[1], inliers01, cloud);
    std::cout << "Stage 4: " << cloud.size() << " initial 3D points\n";
    writePly("stage4_points.ply", cloud);

    // ======================= split point between partners =======================
    // Handed from Stage 4 to Stage 5:
    //   frames (keypoints, descriptors, R, t, P, kpToPoint), K, cloud
    // =============================================================================

    // ---------------- STAGE 5: grow the model (images 2, 3, ...) ----------------
    for (size_t i = 2; i < frames.size(); ++i) {
        Frame& prev = frames[i - 1];
        Frame& curr = frames[i];
        std::vector<cv::DMatch> matches = matchFeatures(prev, curr);

        // Split the matches:
        //  - prev keypoint already has a 3D point -> use it to find curr's pose (PnP)
        //  - otherwise -> a candidate for a new 3D point (triangulate later)
        std::vector<cv::Point3f> objectPoints;   // known 3D points
        std::vector<cv::Point2f> imagePoints;    // where curr sees them
        std::vector<cv::DMatch> newMatches;
        for (const auto& m : matches) {
            auto it = prev.kpToPoint.find(m.queryIdx);
            if (it != prev.kpToPoint.end()) {
                cv::Point3d X = cloud[it->second];
                objectPoints.emplace_back((float)X.x, (float)X.y, (float)X.z);
                imagePoints.push_back(curr.keypoints[m.trainIdx].pt);
                curr.kpToPoint[m.trainIdx] = it->second;   // curr also sees this point
            } else {
                newMatches.push_back(m);
            }
        }
        if (objectPoints.size() < 6) { std::cout << "Stage 5: stopped at image " << i << "\n"; break; }

        cv::Mat rvec, tvec, pnpInliers;
        cv::solvePnPRansac(objectPoints, imagePoints, K, cv::noArray(),
                           rvec, tvec, false, 100, 4.0f, 0.99, pnpInliers);
        cv::Rodrigues(rvec, curr.R);             // rvec (3 numbers) -> R (3x3)
        curr.t = tvec;
        computeP(curr, K);

        triangulate(prev, curr, newMatches, cloud);   // Stage 4 again
        std::cout << "Stage 5: image " << i << " placed (" << pnpInliers.rows
                  << " PnP inliers), cloud now " << cloud.size() << " points\n";

        // OUR WORK: bundle adjustment would go here (every few images and at the
        // end): refine all R, t and cloud points together by minimizing
        // reprojection error. OpenCV does not provide this.
    }
    writePly("stage5_points.ply", cloud);

    // ---------------- STAGES 6-7: dense + mesh ----------------
    // Not OpenCV. OUR WORK: export cameras (K, R, t) + images in COLMAP's
    // text format, then run COLMAP's image_undistorter, patch_match_stereo,
    // stereo_fusion and poisson_mesher.
    std::cout << "Done. Wrote stage4_points.ply and stage5_points.ply\n";
    return 0;
}
