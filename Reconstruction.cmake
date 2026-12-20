slam_shared_library(OPTIMIZE_LYJ
    keydrive/Optimizer/defaultSolver.cpp
    keydrive/Optimizer/optimizerKeyDrive.cpp
    optimizerImp/optimizerTex.cpp
    optimizerImp/EpipolarPoseOptimizer.cpp
    optimizerImp/Factor/EpipolarRayFactor.cpp
    optimizerImp/RelativePoseOptimizer.cpp
    optimizerImp/RelativeDirection.cpp
    optimizerImp/RotationInitialization.cpp
    optimizerImp/LandmarkOptimizer.cpp
    optimizerImp/LineOptimizer.cpp
    optimizerImp/SurfacePointLineOptimizer.cpp
    optimizerImp/TextureMeshOptimizer.cpp)
slam_headers(OPTIMIZE_LYJ optimizerImp keydrive)
target_link_libraries(OPTIMIZE_LYJ PUBLIC ImageProcess_LYJ)
if(SLAM_LYJ_USE_CHOLMOD)
    find_package(CHOLMOD CONFIG REQUIRED)
    if(TARGET SuiteSparse::CHOLMOD)
        target_link_libraries(OPTIMIZE_LYJ PRIVATE SuiteSparse::CHOLMOD)
    else()
        target_link_libraries(OPTIMIZE_LYJ PRIVATE SuiteSparse::cholmod)
    endif()
    target_compile_definitions(OPTIMIZE_LYJ PRIVATE SLAM_LYJ_USE_CHOLMOD=1)
endif()
if(MSVC)
    target_compile_options(OPTIMIZE_LYJ PRIVATE /bigobj)
endif()
foreach(factor EPIPOLAR REPROJECTION)
    if(SLAM_LYJ_USE_MANUAL_${factor}_FACTOR)
        target_compile_definitions(OPTIMIZE_LYJ PUBLIC USE_MANUAL_${factor}_FACTOR=1)
    endif()
endforeach()
