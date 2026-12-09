cmake_minimum_required(VERSION 3.20)

project(vol_surface_cpp
    VERSION 0.1.0
    DESCRIPTION "C++20 SABR/SVI Volatility Surface Calibrator, No-Arbitrage Validator, and Dupire Local Volatility Engine"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VOLSURF_BUILD_TESTS "Build C++ unit tests" ON)
option(VOLSURF_BUILD_BENCHMARKS "Build C++ benchmarks" ON)
option(VOLSURF_BUILD_PYTHON "Build pybind11 Python extension module" ON)
option(VOLSURF_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(VOLSURF_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

function(volsurf_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive-)
        if(VOLSURF_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
            -Wshadow
            -Wconversion
        )
        if(VOLSURF_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
        if(VOLSURF_ENABLE_SANITIZERS)
            target_compile_options(${target_name} PRIVATE
                -fsanitize=address,undefined
                -fno-omit-frame-pointer
            )
            target_link_options(${target_name} PRIVATE
                -fsanitize=address,undefined
            )
        endif()
    endif()
endfunction()

add_library(volsurf_core STATIC
    src/sabr.cpp
    src/svi.cpp
    src/ssvi.cpp
    src/dupire.cpp
    src/greeks.cpp
    src/pde_pricer.cpp
    src/mc_pricer.cpp
    src/market_data.cpp
    src/optimizer.cpp
    src/calibration/surface_calibration.cpp
    src/calibration/sabr_calibration.cpp
    src/calibration/svi_calibration.cpp
    src/calibration/ssvi_calibration.cpp
)
target_include_directories(volsurf_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
set_target_properties(volsurf_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
volsurf_configure_target(volsurf_core)

if(VOLSURF_BUILD_TESTS)
    enable_testing()
    foreach(test_name IN ITEMS
        test_sabr_asymptotics
        test_svi_arbitrage
        test_ssvi
        test_greeks
        test_dupire_pde
        test_market_data
        test_mc_pricer
        test_optimizers
        test_dupire
    )
        add_executable(${test_name} "tests/${test_name}.cpp")
        target_link_libraries(${test_name} PRIVATE volsurf_core)
        target_compile_definitions(${test_name} PRIVATE VOLSURF_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        volsurf_configure_target(${test_name})
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
endif()

if(VOLSURF_BUILD_BENCHMARKS)
    add_executable(bench_calibration benchmarks/bench_calibration.cpp)
    target_link_libraries(bench_calibration PRIVATE volsurf_core)
    volsurf_configure_target(bench_calibration)
endif()

if(VOLSURF_BUILD_PYTHON AND NOT VOLSURF_ENABLE_SANITIZERS)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(volsurf_cpp python/bindings.cpp)
    target_link_libraries(volsurf_cpp PRIVATE volsurf_core)
    volsurf_configure_target(volsurf_cpp)
    if(MINGW)
        target_link_options(volsurf_cpp PRIVATE -static-libstdc++ -static-libgcc)
    endif()
    install(TARGETS volsurf_cpp LIBRARY DESTINATION .)
    install(FILES python/volsurf_cpp.pyi DESTINATION .)
endif()
