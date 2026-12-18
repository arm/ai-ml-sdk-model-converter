#
# SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

cmake_minimum_required(VERSION 3.31)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH
    ${CMAKE_CURRENT_LIST_DIR}/cmake/
)

project(ModelConverter
    DESCRIPTION "ML SDK Model Converter"
    LANGUAGES CXX C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# Compile defines
add_compile_definitions(
    "$<$<NOT:$<CONFIG:DEBUG>>:NDEBUG>")

if("${CMAKE_SOURCE_DIR}" STREQUAL "${CMAKE_BINARY_DIR}")
    message(FATAL_ERROR "${CMAKE_PROJECT_NAME} requires an out of source build.")
endif()


#############################################################################
# Options
#############################################################################

option(MODEL_CONVERTER_BUILD_TESTS "Build Model Converter tests" OFF)
option(MODEL_CONVERTER_ENABLE_COVERAGE "Enable coverage build" OFF)
option(MODEL_CONVERTER_ENABLE_LTO "Enable Link Time Optimization when CMAKE_BUILD_TYPE=Release" ON)
option(MODEL_CONVERTER_STRIP_INSTALL "Strip the installed Linux Release executable" ON)
set(MODEL_CONVERTER_LOG_TRACE_MASK "" CACHE STRING "Log trace enable mask")

if(MODEL_CONVERTER_ENABLE_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        message(FATAL_ERROR "MODEL_CONVERTER_ENABLE_COVERAGE requires GCC")
    endif()
    if(CMAKE_CROSSCOMPILING)
        message(FATAL_ERROR "MODEL_CONVERTER_ENABLE_COVERAGE is only supported for native builds")
    endif()
endif()

function(model_converter_configure_target target_name)
    # Enforce exception-free C++ even when a custom toolchain is used.
    target_compile_options(${target_name} PRIVATE
        ${ML_SDK_MODEL_CONVERTER_COMPILE_OPTIONS}
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-fno-exceptions>"
        "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/EHs-c->"
    )
    target_compile_definitions(${target_name} PRIVATE
        "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:_HAS_EXCEPTIONS=0>"
    )

    if(NOT MODEL_CONVERTER_ENABLE_COVERAGE)
        return()
    endif()

    target_compile_options(${target_name} PRIVATE --coverage -O0 -g)

    set(coverage_private_link_types EXECUTABLE SHARED_LIBRARY MODULE_LIBRARY)
    get_target_property(target_type ${target_name} TYPE)
    if(target_type STREQUAL "STATIC_LIBRARY")
        target_link_options(${target_name} INTERFACE --coverage)
    elseif(target_type IN_LIST coverage_private_link_types)
        target_link_options(${target_name} PRIVATE --coverage)
    endif()
endfunction()

set(MODEL_CONVERTER_PACKAGE_NAME ${PROJECT_NAME})
set(MODEL_CONVERTER_NAMESPACE ${PROJECT_NAME})
if(NOT (CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR) AND ML_SDK_GENERATE_CPACK)
    set(MODEL_CONVERTER_PACKAGE_NAME "ai_ml_sdk_for_vulkan")
else()
    set(CPACK_PACKAGE_NAME "ai_ml_sdk_model_converter")
endif()

#############################################################################
# Definitions
#############################################################################

include(flatbuffers)
include(vgf-lib)
include(llvm-project)
include(tosa-tools)
include(json)
include(version)

set(DEFAULT_CMAKE_BUILD_TYPE "Debug")
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "No build type selected, default to ${DEFAULT_CMAKE_BUILD_TYPE}")
    set(CMAKE_BUILD_TYPE "${DEFAULT_CMAKE_BUILD_TYPE}" CACHE STRING "Build type (default ${DEFAULT_CMAKE_BUILD_TYPE})" FORCE)
endif()

# Make this global - we're building DLLs
set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)

# LTO/IPO support. Only enable in Release mode
if(NOT ${CMAKE_BUILD_TYPE} STREQUAL "Debug" AND NOT MODEL_CONVERTER_ENABLE_COVERAGE AND MODEL_CONVERTER_ENABLE_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT MODEL_CONVERTER_LTO_SUPPORTED)
    if(MODEL_CONVERTER_LTO_SUPPORTED)
        message(STATUS "Looking for IPO support - Success")
    else()
        message(STATUS "Looking for IPO support - Not found")
    endif()
else()
    set(MODEL_CONVERTER_LTO_SUPPORTED OFF)
endif()

#############################################################################
# Top level targets, Table Gen Dialect Libraries
#############################################################################

set(LLVM_TARGET_DEFINITIONS src/include/passes.td)
mlir_tablegen(passes.hpp.inc -gen-pass-decls)
add_public_tablegen_target(MLIRModelConverterPasses)

set(LLVM_TARGET_DEFINITIONS src/vgf-dialect/VGFDialect.td)
mlir_tablegen(VGFDialect.h.inc -gen-dialect-decls --dialect=vgf)
mlir_tablegen(VGFDialect.cpp.inc -gen-dialect-defs --dialect=vgf)
add_public_tablegen_target(MLIRVGFDialectIncGen)

set(LLVM_TARGET_DEFINITIONS src/vgf-dialect/VGFOps.td)
mlir_tablegen(VGFOps.h.inc -gen-op-decls)
mlir_tablegen(VGFOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(MLIRVGFOpsIncGen)

set(LLVM_TARGET_DEFINITIONS src/vgf-dialect/VGFEnums.td)
mlir_tablegen(VGFAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=vgf)
mlir_tablegen(VGFAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=vgf)
mlir_tablegen(VGFEnums.h.inc -gen-enum-decls)
mlir_tablegen(VGFEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRVGFAttributesIncGen)

set(CONVERTER_PASS_LIB_SOURCES
    "src/conversion/check_sparsity.cpp"
    "src/conversion/assign_grapharm_interface_var_abi.cpp"
    "src/conversion/dense_resource_inliner.cpp"
    "src/conversion/model_partition_common.cpp"
    "src/conversion/model_partition_marking.cpp"
    "src/conversion/model_partitioning.cpp"
    "src/conversion/resource_planner.cpp"
    "src/conversion/serialize_vgf.cpp"
    "src/conversion/signless_integer_marking.cpp"
    "src/conversion/verify_shaped_tensors.cpp"
    "src/conversion/vgf_constants.cpp"
    "src/utils.cpp"
    "src/vgf-dialect/VGFDialect.cpp"
)

set(CONVERTER_PASS_LIB_DEPENDENCIES
    flatbuffers::flatbuffers
    nlohmann_json::nlohmann_json
    MLIRFuncDialect
    MLIRPass
    MLIRSPIRVDialect
    MLIRSPIRVSerialization
    MLIRTosaDialect
    MLIRTosaToSPIRVTosa
    MLIRTransforms
    VGF::vgf
    tosa::tosa_serialization_lib
)

set(CONVERTER_DRIVER_LIB_DEPENDENCIES
    MLIRFuncDialect
    MLIRParser
    MLIRSPIRVTransforms
    MLIRTosaDialect
    MLIRTosaTransforms
    model-converter-passes-lib
    tosa_serialize
)

add_library(model-converter-passes-lib STATIC ${CONVERTER_PASS_LIB_SOURCES})
target_compile_definitions(model-converter-passes-lib PRIVATE
    $<$<BOOL:${MODEL_CONVERTER_LOG_TRACE_MASK}>:LOG_TRACE_ENABLE=${MODEL_CONVERTER_LOG_TRACE_MASK}>
)
target_include_directories(model-converter-passes-lib PUBLIC src)
target_include_directories(model-converter-passes-lib SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(model-converter-passes-lib PUBLIC ${CONVERTER_PASS_LIB_DEPENDENCIES})
target_compile_options(model-converter-passes-lib PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/Zc:preprocessor>)
model_converter_configure_target(model-converter-passes-lib)

add_dependencies(model-converter-passes-lib
                MLIRModelConverterPasses
                MLIRVGFDialectIncGen
                MLIRVGFOpsIncGen
                MLIRVGFAttributesIncGen)

add_library(model-converter-driver-lib STATIC "src/compiler.cpp")
target_compile_definitions(model-converter-driver-lib PRIVATE
    $<$<BOOL:${MODEL_CONVERTER_LOG_TRACE_MASK}>:LOG_TRACE_ENABLE=${MODEL_CONVERTER_LOG_TRACE_MASK}>
)
target_include_directories(model-converter-driver-lib PUBLIC src)
target_include_directories(model-converter-driver-lib SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(model-converter-driver-lib PUBLIC ${CONVERTER_DRIVER_LIB_DEPENDENCIES})
model_converter_configure_target(model-converter-driver-lib)

add_executable(model-converter "src/main.cpp")
target_link_libraries(model-converter PRIVATE model-converter-driver-lib)
model_converter_configure_target(model-converter)

mlsdk_generate_version_header(
    TARGET model-converter
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/version.hpp.in"
    DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/generated/version.hpp"
    DEPENDENCIES
        flatbuffers
        LLVM
        MLIR
        VGF
        tosa_serialize
        nlohmann_json
)

add_executable(${MODEL_CONVERTER_NAMESPACE}::model-converter ALIAS model-converter)

include(GNUInstallDirs)
install(TARGETS model-converter EXPORT ${MODEL_CONVERTER_PACKAGE_NAME}Config)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_STRIP AND MODEL_CONVERTER_STRIP_INSTALL
    AND NOT MODEL_CONVERTER_ENABLE_COVERAGE)
    set(installed_converter "$<INSTALL_PREFIX>/")
    cmake_path(APPEND installed_converter "${CMAKE_INSTALL_BINDIR}" "$<TARGET_FILE_NAME:model-converter>")
    string(PREPEND installed_converter "\$ENV{DESTDIR}")
    install(CODE "
        if($<CONFIG:Release> AND NOT CMAKE_INSTALL_DO_STRIP AND NOT IS_SYMLINK \"${installed_converter}\")
            execute_process(COMMAND \"${CMAKE_STRIP}\" \"${installed_converter}\" COMMAND_ERROR_IS_FATAL ANY)
        endif()
    ")
endif()


if(MODEL_CONVERTER_BUILD_TESTS)
    add_custom_target(model-converter-tests ALL DEPENDS vgfpy)
endif()

###############################################################################
# Packaging
###############################################################################

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(cmake/package.cmake)
    mlsdk_package(PACKAGE_NAME ${MODEL_CONVERTER_PACKAGE_NAME}
        NAMESPACE ${MODEL_CONVERTER_NAMESPACE}
        LICENSES "${CMAKE_CURRENT_LIST_DIR}/LICENSES/Apache-2.0.txt"
            "${CMAKE_CURRENT_LIST_DIR}/LICENSES/LLVM-exception.txt")
endif()

###############################################################################
# MLIR Optimizer
###############################################################################
if(MODEL_CONVERTER_BUILD_TESTS)
    add_llvm_executable(model-converter-opt src/opt.cpp)

    target_include_directories(model-converter-opt PRIVATE src)
    target_include_directories(model-converter-opt SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

    target_link_libraries(model-converter-opt PRIVATE
        MLIROptLib
        MLIRTosaTransforms
        model-converter-passes-lib)

    add_dependencies(model-converter-opt model-converter-passes-lib)

    llvm_update_compile_flags(model-converter-opt)
    model_converter_configure_target(model-converter-opt)
    mlir_check_all_link_libraries(model-converter-opt)

    # LLVM applies this stack size to targets in its own directory tree, but
    # that setting does not propagate back to this parent project. The default
    # 1 MiB stack is insufficient for Windows AddressSanitizer builds.
    if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
        target_link_options(model-converter-opt PRIVATE "/STACK:10000000")
    endif()

    add_subdirectory(test/lit)
endif()
unset(MODEL_CONVERTER_BUILD_TESTS CACHE)
