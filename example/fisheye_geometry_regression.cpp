#include "base/CameraModule.h"
#include "base/Triangler.h"
#include "matcher/matcherTex.h"
#include "optimizerImp/optimizerTex.h"
#include "optimizerImp/Factor/SymFactor.h"
#include <iostream>
#include <stdexcept>
#include <random>
#ifdef SLAM_LYJ_USE_EXTERNAL_POSELIB
#include <PoseLib/misc/camera_models.h>
#endif

using namespace COMMON_LYJ;
using namespace SLAM_LYJ_Tex;
using namespace OPTIMIZE_KEY_LYJ;

static void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}

static const std::vector<double> calibration = {
    96.96632288052999, 97.19866069384328, 180., 180.,
    .041254381773141682, -.0098295274551544, .008283682518487505, -.002523806216465584};

static CameraPose cameraPoseWithRotation(const Eigen::Matrix3d& rotation)
{
    CameraPose pose;
    pose.valid = true;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            pose.R(row, col) = rotation(row, col);
    return pose;
}

static void priorRotationCheck()
{
    const Pose3D prior1(
        Eigen::AngleAxisd(25.0 * CV_PI / 180.0, Eigen::Vector3d::UnitX()).toRotationMatrix(),
        Eigen::Vector3d::Zero());
    const Pose3D prior2(
        Eigen::AngleAxisd(-20.0 * CV_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix(),
        Eigen::Vector3d::Zero());
    const Eigen::Matrix3d priorRelative = prior2.getR() * prior1.getR().transpose();
    require(std::abs(MatcherTex::relativeRotationErrorDegrees(
        prior1, prior2, cameraPoseWithRotation(priorRelative))) < 1e-8,
        "matching prior relative rotation has nonzero error");
    const Eigen::Matrix3d error29 = Eigen::AngleAxisd(
        29.0 * CV_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Eigen::Matrix3d error31 = Eigen::AngleAxisd(
        31.0 * CV_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    require(MatcherTex::isRelativeRotationConsistent(
        prior1, prior2, cameraPoseWithRotation(error29 * priorRelative), 30.0),
        "relative rotation below threshold rejected");
    require(!MatcherTex::isRelativeRotationConsistent(
        prior1, prior2, cameraPoseWithRotation(error31 * priorRelative), 30.0),
        "relative rotation above threshold accepted");
}

static void geometry()
{
    FisheyeCamera camera(360, 360, calibration);
    const double limit = fisheye_geometry::thetaLimit(calibration.data());
    require(std::abs(limit * 180 / fisheye_geometry::pi - 106.46480215416409) < 1e-8, "fold angle");
    double maxError = 0;
#ifdef SLAM_LYJ_USE_EXTERNAL_POSELIB
    poselib::Camera backend("OPENCV_FISHEYE", calibration, 360, 360);
    double backendError = 0;
#endif
    for (int i = 0; i < 10000; ++i)
    {
        const double theta = (limit - 1e-4) * i / 9999.;
        const double phi = i * .71;
        const Eigen::Vector3d ray(std::sin(theta)*std::cos(phi), std::sin(theta)*std::sin(phi), std::cos(theta));
        Eigen::Vector2d uv;
        camera.world2Image(ray, uv);
        Eigen::Vector3d restored;
        camera.image2Ray(uv.x(), uv.y(), restored);
        require(restored.allFinite(), "valid ray rejected");
        maxError = std::max(maxError, (ray-restored).norm());
#ifdef SLAM_LYJ_USE_EXTERNAL_POSELIB
        Eigen::Vector3d externalRay;
        backend.unproject(uv, &externalRay);
        require(externalRay.allFinite(), "PoseLib unprojection invalid");
        backendError = std::max(backendError, (ray-externalRay).norm());
#endif
    }
    require(maxError < 1e-8, "ray roundtrip");
#ifdef SLAM_LYJ_USE_EXTERNAL_POSELIB
    std::cout << "poselib_ray_max=" << backendError << "\n";
    // Report the external backend's error separately near the calibration fold.
#endif
    Eigen::Vector2d uv;
    camera.world2Image(Eigen::Vector3d(0, 0, -1), uv);
    require(!uv.allFinite(), "back axis must not project to center");
    camera.world2Image(Eigen::Vector3d(std::sin(limit+.1), 0, std::cos(limit+.1)), uv);
    require(!uv.allFinite(), "folded ray accepted");
    Eigen::Vector3d ray;
    camera.image2Ray(10000, 10000, ray);
    require(!ray.allFinite(), "out-of-domain pixel accepted");
    // A polynomial with multiple derivative roots must stop at the first.
    auto folded = calibration;
    folded[4] = -1./3.; folded[5] = .2/5.; folded[6] = folded[7] = 0;
    require(std::abs(fisheye_geometry::thetaLimit(folded.data()) - std::sqrt((1-std::sqrt(.2))/.4)) < 1e-10, "first root");
    const std::vector<Pose3D> poses{Pose3D(), Pose3D(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-.3,.1,0))};
    const std::vector<const CameraModule*> cams{&camera, &camera};
    TrianglerPoint3D triangulator;
    for (const Eigen::Vector3d point : {Eigen::Vector3d(.2,.1,2), Eigen::Vector3d(2,.2,-.3)})
    {
        std::vector<Eigen::Vector2d> obs(2);
        for (int i=0;i<2;++i) camera.world2Image(poses[i]*point, obs[i]);
        Eigen::Vector3d out;
        require(triangulator.runDirect(obs, poses, cams, out), "valid triangulation failed");
        require((out-point).norm()<1e-9, "triangulation inaccurate");
        obs[0].setConstant(10000);
        require(!triangulator.runDirect(obs, poses, cams, out), "invalid triangulation accepted");
    }
    std::cout << "ray_roundtrip_max=" << maxError << "\n";
}

static void factorAxis()
{
    OptVarSymPoseEuler6 pose;
    Eigen::Matrix<double,3,4> twc;
    twc.leftCols<3>() = Eigen::AngleAxisd(.4, Eigen::Vector3d::UnitY()).toRotationMatrix();
    twc.col(3) = Eigen::Vector3d(.3,.2,-.1);
    pose.setData(twc.data());
    OptVarSymPoint3 point;
    Eigen::Vector3d pw = twc.leftCols<3>() * Eigen::Vector3d(0,0,2) + twc.col(3);
    point.setData(pw.data());
    OptVarSymFisheyeCamera8 camera;
    camera.setData(calibration.data());
    std::vector<OptVarAbr*> vars{&pose,&point,&camera};
    OptFactorSymReprojectionFisheye factor(0,1,2,180,180);
    OptFactorMatrix mat;
    factor.cal_hessian(vars,mat);
    Eigen::Matrix<double,2,6> numeric;
    constexpr double h=1e-6;
    FisheyeCamera cam(360,360,calibration);
    for(int i=0;i<6;++i)
    {
        auto plus=pose, minus=pose;
        double d[6]={}; d[i]=h; plus.update(d); d[i]=-h; minus.update(d);
        auto project=[&](const OptVarSymPoseEuler6& p) {
            const auto t=p.getEigen(); Eigen::Vector2d uv;
            cam.world2Image(t.leftCols<3>().transpose()*(pw-t.col(3)),uv); return uv;
        };
        numeric.col(i)=(project(plus)-project(minus))/(2*h);
    }
    const double error=(mat.hessianRef(0,0)-numeric.transpose()*numeric).norm();
    require(error < 1e-3, "axis pose Jacobian");
    std::cout << "axis_hessian_error=" << error << "\n";
}

static void rigBundle(bool subFirst)
{
    MultiCameraRig rig;
    const Pose3D extrinsic(Eigen::AngleAxisd(.12,Eigen::Vector3d::UnitY()).toRotationMatrix(), Eigen::Vector3d(.12,.01,0));
    rig.setSubCameraPose(1,extrinsic);
    std::vector<MultiFrameDataTex> frames(12);
    std::vector<FrameDataTex*> pointers;
    for(int i=0;i<12;++i)
    {
        auto& f=frames[i]; f.id=i; f.frameId=i/2; f.subTexId=(i%2) ^ int(subFirst);
        f.cameraRig=&rig; f.cam=std::make_shared<FisheyeCamera>(360,360,calibration); f.registered=true;
        f.Tcw=Pose3D(Eigen::Matrix3d::Identity(),Eigen::Vector3d(-.04*(i/2),0,0)); pointers.push_back(&f);
    }
    std::vector<Eigen::Vector3d> truth;
    std::vector<Landmark> landmarks(160);
    std::vector<Landmark*> lptrs;
    for(int j=0;j<160;++j)
    {
        const double theta=(j%20)/19.*1.65, phi=j*.71;
        Eigen::Vector3d p(2*std::sin(theta)*std::cos(phi),2*std::sin(theta)*std::sin(phi),2*std::cos(theta));
        truth.push_back(p);
        auto& l=landmarks[j]; l.id=j; l.position=cv::Point3d(p.x()+.003,p.y()-.002,p.z()+.002);
        for(int i=0;i<12;++i)
        {
            Eigen::Vector2d uv; frames[i].cam->world2Image(frames[i].getTcw()*p,uv);
            if(!uv.allFinite()) continue;
            l.observations.emplace_back(i,int(frames[i].orbKeypoints.size()));
            frames[i].orbKeypoints.emplace_back(cv::Point2f(float(uv.x()),float(uv.y())),1.f);
        }
        lptrs.push_back(&l);
    }
    OptimizerTex::LandmarkOptimizeOptions options;
    options.fixed_views={0,1}; // Fix the first rig pose; all other poses and points optimize.
    for(int i=2;i<12;++i) frames[i].Tcw.gett().y()+=.001*std::sin(i/2.);
    require(OptimizerTex::optimizeLandmarksKeyDrive(pointers,lptrs,options,nullptr),"rig BA failed");
    double maxError=0;
    for(int j=0;j<160;++j)
        maxError=std::max(maxError,(Eigen::Vector3d(landmarks[j].position.x,landmarks[j].position.y,landmarks[j].position.z)-truth[j]).norm());
    for(int i=0;i<12;i+=2)
    {
        require((frames[i].Tcw.gett()-frames[i+1].Tcw.gett()).norm()<1e-12,"rig pose not shared");
        require(frames[i].cam->parameters()==calibration && frames[i+1].cam->parameters()==calibration,"intrinsics changed");
    }
    std::cout << "rig_BA_sub_first=" << subFirst << " point_max=" << maxError << "\n";
    require(maxError<1e-4,"rig BA inaccurate");
}

int main()
{
    try { priorRotationCheck(); geometry(); factorAxis(); rigBundle(false); rigBundle(true); }
    catch(const std::exception& e) { std::cerr << "FAIL: " << e.what() << "\n"; return 1; }
    std::cout << "PASS\n";
}
