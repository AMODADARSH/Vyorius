cmake_minimum_required(VERSION 3.18)
project(RoboticArmControl VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ─── Platform definitions ─────────────────────────────────────────────────────
if(MSVC)
    add_compile_definitions(_USE_MATH_DEFINES)
    add_compile_options(/W4 /EHsc)
else()
    add_compile_options(-Wall -Wextra -O2)
endif()

# ─── Eigen (header-only, auto-downloaded) ─────────────────────────────────────
include(FetchContent)

FetchContent_Declare(
    Eigen3
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG        3.4.0
    GIT_SHALLOW    TRUE
    GIT_PROGRESS   TRUE
)
set(EIGEN_BUILD_DOC        OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_PKGCONFIG  OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING          OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(Eigen3)

message(STATUS "Eigen3 available via FetchContent")

# ─── Core library (shared by all targets) ─────────────────────────────────────
set(CORE_SOURCES
    src/robot_arm.cpp
    src/ik_solver.cpp
    src/motion_planner.cpp
    src/obstacle.cpp
    src/controller.cpp
)

add_library(roboarm_core STATIC ${CORE_SOURCES})
target_include_directories(roboarm_core PUBLIC include)
target_link_libraries(roboarm_core PUBLIC Eigen3::Eigen)

# ─── Algorithmic demo ─────────────────────────────────────────────────────────
add_executable(robotic_arm_algorithmic src/main_algorithmic.cpp)
target_link_libraries(robotic_arm_algorithmic PRIVATE roboarm_core)

# ─── ONNX Runtime (pre-built binary, auto-downloaded) ─────────────────────────
option(USE_ONNXRUNTIME "Download & link ONNX Runtime for ML inference" ON)

if(USE_ONNXRUNTIME)
    set(ORT_VERSION "1.16.3")

    if(WIN32)
        set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-win-x64-${ORT_VERSION}.zip")
    elseif(APPLE)
        if(CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
            set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-osx-arm64-${ORT_VERSION}.tgz")
        else()
            set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-osx-x86_64-${ORT_VERSION}.tgz")
        endif()
    else()
        set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz")
    endif()

    FetchContent_Declare(onnxruntime_prebuilt URL ${ORT_URL})
    FetchContent_GetProperties(onnxruntime_prebuilt)
    if(NOT onnxruntime_prebuilt_POPULATED)
        message(STATUS "Downloading ONNX Runtime ${ORT_VERSION} …")
        FetchContent_Populate(onnxruntime_prebuilt)
    endif()

    set(ORT_ROOT ${onnxruntime_prebuilt_SOURCE_DIR})

    # Create imported shared-library target.
    add_library(onnxruntime SHARED IMPORTED)
    set_target_properties(onnxruntime PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${ORT_ROOT}/include"
    )

    if(WIN32)
        set_target_properties(onnxruntime PROPERTIES
            IMPORTED_IMPLIB   "${ORT_ROOT}/lib/onnxruntime.lib"
            IMPORTED_LOCATION "${ORT_ROOT}/lib/onnxruntime.dll"
        )
    elseif(APPLE)
        set_target_properties(onnxruntime PROPERTIES
            IMPORTED_LOCATION "${ORT_ROOT}/lib/libonnxruntime.dylib"
        )
    else()
        set_target_properties(onnxruntime PROPERTIES
            IMPORTED_LOCATION "${ORT_ROOT}/lib/libonnxruntime.so"
        )
    endif()

    # ML IK library
    add_library(roboarm_ml STATIC src/ml_ik_solver.cpp)
    target_include_directories(roboarm_ml PUBLIC include)
    target_link_libraries(roboarm_ml PUBLIC roboarm_core onnxruntime)
    target_compile_definitions(roboarm_ml PUBLIC USE_ONNXRUNTIME)

    # ML demo executable
    add_executable(robotic_arm_ml src/main_ml.cpp)
    target_link_libraries(robotic_arm_ml PRIVATE roboarm_ml)

    # Copy DLL next to executable on Windows.
    if(WIN32)
        add_custom_command(TARGET robotic_arm_ml POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${ORT_ROOT}/lib/onnxruntime.dll"
                    $<TARGET_FILE_DIR:robotic_arm_ml>
        )
    endif()

    message(STATUS "ONNX Runtime enabled (${ORT_ROOT})")
else()
    # Build ML solver without ONNX (analytical fallback only).
    add_library(roboarm_ml STATIC src/ml_ik_solver.cpp)
    target_include_directories(roboarm_ml PUBLIC include)
    target_link_libraries(roboarm_ml PUBLIC roboarm_core)

    add_executable(robotic_arm_ml src/main_ml.cpp)
    target_link_libraries(robotic_arm_ml PRIVATE roboarm_ml)

    message(STATUS "ONNX Runtime DISABLED — ML solver falls back to analytical")
endif()

# ─── Tests ─────────────────────────────────────────────────────────────────────
enable_testing()

add_executable(test_fk      tests/test_fk.cpp)
add_executable(test_ik      tests/test_ik.cpp)
add_executable(test_motion  tests/test_motion.cpp)

target_link_libraries(test_fk     PRIVATE roboarm_core)
target_link_libraries(test_ik     PRIVATE roboarm_core)
target_link_libraries(test_motion PRIVATE roboarm_core)

add_test(NAME FK_Tests          COMMAND test_fk)
add_test(NAME IK_Tests          COMMAND test_ik)
add_test(NAME MotionPlan_Tests  COMMAND test_motion)
