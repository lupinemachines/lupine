cmake_minimum_required(VERSION 3.18)

project(LupineProject LANGUAGES C CXX)

option(LUPINE_BUILD_CUDA "Build the CUDA client and server backend" ON)
option(LUPINE_BUILD_NVML "Build the NVML client and server backend" ON)
option(LUPINE_BUILD_HIP
       "Build the HIP client and server backend when HIP SDK headers are available"
       ON)
if(APPLE)
    set(LUPINE_BUILD_SERVER_DEFAULT OFF)
else()
    set(LUPINE_BUILD_SERVER_DEFAULT ON)
endif()
option(LUPINE_BUILD_SERVER "Build the RPC server"
       ${LUPINE_BUILD_SERVER_DEFAULT})
set(LUPINE_CUDA_DRIVER_LIBRARY "" CACHE FILEPATH
    "CUDA driver library or stub to use without a complete CUDA Toolkit")
set(LUPINE_CUDA_VERSION_OVERRIDE "" CACHE STRING
    "CUDA version reported by an SDK-free server build")
set(LUPINE_PRECOMPILED_OPS "" CACHE PATH
    "Optional directory containing precompiled device operations")
set(LUPINE_CLIENT_BUNDLE_INPUT "" CACHE PATH
    "Directory containing staged native clients to embed in the server")

# Sanitizers are applied only to the CPU-only *_test executables. Set to a
# -fsanitize value such as "address,undefined" or "thread"; empty disables.
set(LUPINE_SANITIZE "" CACHE STRING
    "Sanitizer for CPU test targets (e.g. address,undefined or thread)")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)
find_package(Threads REQUIRED)

set(LUPINE_MANYLINUX OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
   "$ENV{AUDITWHEEL_POLICY}" STREQUAL "manylinux_2_28")
    set(LUPINE_MANYLINUX ON)
    include(ExternalProject)
    include(FetchContent)
    include(ProcessorCount)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    find_package(Perl REQUIRED)
    find_program(LUPINE_MAKE_EXECUTABLE NAMES gmake make REQUIRED)

    ProcessorCount(LUPINE_BUILD_JOBS)
    if(NOT LUPINE_BUILD_JOBS)
        set(LUPINE_BUILD_JOBS 2)
    endif()

    set(LUPINE_OPENSSL_PREFIX
        "${CMAKE_BINARY_DIR}/manylinux/openssl")
    file(MAKE_DIRECTORY "${LUPINE_OPENSSL_PREFIX}/include")

    function(lupine_add_manylinux_nghttp2)
        set(BUILD_SHARED_LIBS OFF)
        set(BUILD_STATIC_LIBS ON)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON)
        set(ENABLE_LIB_ONLY ON)
        FetchContent_Declare(lupine_manylinux_nghttp2
        URL
            https://github.com/nghttp2/nghttp2/releases/download/v1.70.0/nghttp2-1.70.0.tar.gz
        URL_HASH
            SHA256=aa317e2cf9dca6afa0aed68f8fad6ff303ec6982e25a78c75c0b65e2b9b3ded5)
        FetchContent_MakeAvailable(lupine_manylinux_nghttp2)
    endfunction()
    lupine_add_manylinux_nghttp2()
    set(NGHTTP2_INCLUDE_DIR "")
    set(NGHTTP2_LIBRARY nghttp2_static)

    ExternalProject_Add(lupine_manylinux_openssl_external
        URL
            https://github.com/openssl/openssl/releases/download/openssl-3.5.8/openssl-3.5.8.tar.gz
        URL_HASH
            SHA256=a8f84a39918ec6415ce765d9b429d313ba97b8143169c172e734b9514464f5b2
        BUILD_IN_SOURCE TRUE
        CONFIGURE_COMMAND
            ${PERL_EXECUTABLE} <SOURCE_DIR>/Configure
            --prefix=${LUPINE_OPENSSL_PREFIX}
            --openssldir=/etc/ssl
            --libdir=lib
            no-module
            no-shared
            no-tests
            no-zlib
            -fPIC
        BUILD_COMMAND
            ${LUPINE_MAKE_EXECUTABLE} -j${LUPINE_BUILD_JOBS}
        INSTALL_COMMAND ${LUPINE_MAKE_EXECUTABLE} install_sw
        BUILD_BYPRODUCTS
            ${LUPINE_OPENSSL_PREFIX}/lib/libcrypto.a
            ${LUPINE_OPENSSL_PREFIX}/lib/libssl.a)

    add_library(OpenSSL::Crypto STATIC IMPORTED GLOBAL)
    set_target_properties(OpenSSL::Crypto PROPERTIES
        IMPORTED_LOCATION "${LUPINE_OPENSSL_PREFIX}/lib/libcrypto.a"
        INTERFACE_INCLUDE_DIRECTORIES "${LUPINE_OPENSSL_PREFIX}/include"
        INTERFACE_LINK_LIBRARIES "Threads::Threads;${CMAKE_DL_LIBS}")
    add_dependencies(OpenSSL::Crypto lupine_manylinux_openssl_external)
    add_library(OpenSSL::SSL STATIC IMPORTED GLOBAL)
    set_target_properties(OpenSSL::SSL PROPERTIES
        IMPORTED_LOCATION "${LUPINE_OPENSSL_PREFIX}/lib/libssl.a"
        INTERFACE_INCLUDE_DIRECTORIES "${LUPINE_OPENSSL_PREFIX}/include"
        INTERFACE_LINK_LIBRARIES OpenSSL::Crypto)
    add_dependencies(OpenSSL::SSL lupine_manylinux_openssl_external)
    set(OpenSSL_FOUND TRUE)
else()
    find_path(NGHTTP2_INCLUDE_DIR nghttp2/nghttp2.h REQUIRED)
    if(APPLE)
        # Downloaded drivers must not depend on the build host's Homebrew.
        find_library(LUPINE_MACOS_NGHTTP2_LIBRARY NAMES libnghttp2.a REQUIRED)
        set(NGHTTP2_LIBRARY ${LUPINE_MACOS_NGHTTP2_LIBRARY})
        set(OPENSSL_USE_STATIC_LIBS TRUE)
    else()
        find_library(NGHTTP2_LIBRARY nghttp2 REQUIRED)
    endif()
    find_package(OpenSSL QUIET)
endif()

set(MIN_CUDA_VERSION 11.0)
if(LUPINE_BUILD_CUDA OR LUPINE_BUILD_NVML)
    if(LUPINE_BUILD_SERVER AND LUPINE_BUILD_CUDA AND
       NOT LUPINE_CUDA_DRIVER_LIBRARY)
        find_package(CUDAToolkit REQUIRED)
        if(NOT CUDAToolkit_VERSION)
            message(FATAL_ERROR
                "CUDA Toolkit is required for the CUDA server backend.")
        endif()
        if(CUDAToolkit_VERSION VERSION_LESS MIN_CUDA_VERSION)
            message(FATAL_ERROR
                "CUDA Toolkit must be >= ${MIN_CUDA_VERSION}; found ${CUDAToolkit_VERSION}")
        endif()
        message(STATUS "Found CUDA Toolkit version: ${CUDAToolkit_VERSION}")
    else()
        find_path(LUPINE_CUDA_HEADER_DIR cuda.h
            HINTS
                ${CUDAToolkit_ROOT}/include
                $ENV{CUDA_HOME}/include
                $ENV{CUDA_PATH}/include
                /usr/local/cuda/include
            REQUIRED)
        list(APPEND CUDAToolkit_INCLUDE_DIRS ${LUPINE_CUDA_HEADER_DIR})
        if(LUPINE_BUILD_NVML)
            find_path(LUPINE_NVML_HEADER_DIR nvml.h
                HINTS
                    ${CUDAToolkit_ROOT}/include
                    $ENV{CUDA_HOME}/include
                    $ENV{CUDA_PATH}/include
                    /usr/local/cuda/include
                REQUIRED)
            list(APPEND CUDAToolkit_INCLUDE_DIRS ${LUPINE_NVML_HEADER_DIR})
        endif()
        file(STRINGS "${LUPINE_CUDA_HEADER_DIR}/cuda.h"
             LUPINE_CUDA_VERSION_LINE
             REGEX "^#define CUDA_VERSION +[0-9]+$")
        string(REGEX REPLACE ".*CUDA_VERSION +([0-9]+).*" "\\1"
               LUPINE_CUDA_HEADER_VERSION "${LUPINE_CUDA_VERSION_LINE}")
        message(STATUS
            "Using CUDA API headers version: ${LUPINE_CUDA_HEADER_VERSION}")

        if(LUPINE_BUILD_SERVER AND LUPINE_BUILD_CUDA)
            if(NOT EXISTS "${LUPINE_CUDA_DRIVER_LIBRARY}")
                message(FATAL_ERROR
                    "LUPINE_CUDA_DRIVER_LIBRARY does not exist: ${LUPINE_CUDA_DRIVER_LIBRARY}")
            endif()
            if(NOT LUPINE_CUDA_VERSION_OVERRIDE)
                message(FATAL_ERROR
                    "LUPINE_CUDA_VERSION_OVERRIDE is required with LUPINE_CUDA_DRIVER_LIBRARY")
            endif()
            set(CUDAToolkit_VERSION "${LUPINE_CUDA_VERSION_OVERRIDE}")
            if(CUDAToolkit_VERSION VERSION_LESS MIN_CUDA_VERSION)
                message(FATAL_ERROR
                    "CUDA Toolkit must be >= ${MIN_CUDA_VERSION}; found ${CUDAToolkit_VERSION}")
            endif()
            add_library(CUDA::cuda_driver UNKNOWN IMPORTED)
            set_target_properties(CUDA::cuda_driver PROPERTIES
                IMPORTED_LOCATION "${LUPINE_CUDA_DRIVER_LIBRARY}")
            message(STATUS
                "Using CUDA driver stub for SDK-free server build: ${LUPINE_CUDA_DRIVER_LIBRARY}")
        endif()
    endif()
endif()

if(LUPINE_BUILD_HIP)
    find_path(LUPINE_HIP_INCLUDE_DIR hip/hip_runtime_api.h
        HINTS
            $ENV{HIP_PATH}/include
            $ENV{ROCM_PATH}/include
            /opt/rocm/include)
    if(LUPINE_HIP_INCLUDE_DIR)
        message(STATUS "Found HIP SDK headers: ${LUPINE_HIP_INCLUDE_DIR}")
    else()
        message(STATUS "HIP SDK headers not found; disabling the HIP backend")
        set(LUPINE_BUILD_HIP OFF)
    endif()
endif()

if(LUPINE_BUILD_SERVER AND
   NOT (LUPINE_BUILD_CUDA OR LUPINE_BUILD_NVML OR LUPINE_BUILD_HIP))
    message(FATAL_ERROR
        "LUPINE_BUILD_SERVER requires at least one available backend")
endif()

# A precompiled operations directory lets the SDK-neutral server build consume
# artifacts produced by each backend's SDK. Without one, build the operations
# locally with the available accelerator compilers.
if(LUPINE_BUILD_SERVER AND LUPINE_BUILD_CUDA)
    if(LUPINE_PRECOMPILED_OPS)
        if(NOT IS_DIRECTORY "${LUPINE_PRECOMPILED_OPS}")
            message(FATAL_ERROR
                "LUPINE_PRECOMPILED_OPS is not a directory: ${LUPINE_PRECOMPILED_OPS}")
        endif()
        message(STATUS
            "Using precompiled device operations: ${LUPINE_PRECOMPILED_OPS}")
    elseif(NOT LUPINE_CUDA_DRIVER_LIBRARY)
        enable_language(CUDA)
    else()
        message(FATAL_ERROR
            "LUPINE_PRECOMPILED_OPS is required for an SDK-free CUDA server build")
    endif()
endif()

if(LUPINE_BUILD_SERVER AND LUPINE_BUILD_HIP AND
   NOT CMAKE_VERSION VERSION_LESS 3.21)
    # hipcc defaults to gfx906 alone, which loads but never runs on a newer
    # card, and clang's "native" needs /dev/kfd, so it fails on GPU-less
    # builders and under WSL. Ship a fat binary covering the supported CDNA and
    # RDNA targets instead. This must precede the compiler probe so the probe
    # and the build agree on the targets.
    if(NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES
            gfx90a gfx942 gfx1030 gfx1100 gfx1101 gfx1102 gfx1200 gfx1201)
    endif()
    # The HIP SDK check above only needs headers, which is all the client shim
    # and the server dispatch require. Device code additionally needs a HIP
    # compiler, so the operation is built only where one exists.
    include(CheckLanguage)
    check_language(HIP)
    if(CMAKE_HIP_COMPILER)
        enable_language(HIP)
    endif()
endif()

get_property(lupine_enabled_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if((LUPINE_BUILD_SERVER AND LUPINE_BUILD_CUDA) OR
   "CUDA" IN_LIST lupine_enabled_languages OR
   "HIP" IN_LIST lupine_enabled_languages)
    add_subdirectory(ops)
endif()

function(lupine_internal_target target)
    set_target_properties(${target} PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/codegen
    )
endfunction()

function(lupine_manylinux_client target)
    if(LUPINE_MANYLINUX)
        target_link_options(${target} PRIVATE
            -static-libgcc
            -static-libstdc++
            "LINKER:--exclude-libs,libcrypto.a:libgcc.a:libgcc_eh.a:libnghttp2.a:libssl.a:libstdc++.a")
    endif()
endfunction()

function(lupine_apply_sanitizer target)
    if(LUPINE_SANITIZE)
        target_compile_options(${target} PRIVATE
            -fsanitize=${LUPINE_SANITIZE} -fno-omit-frame-pointer
            -fno-sanitize-recover=all -g)
        target_link_options(${target} PRIVATE -fsanitize=${LUPINE_SANITIZE})
    endif()
endfunction()

if(LUPINE_SANITIZE)
    set(LUPINE_TEST_TIMEOUT_SCALE 8)
else()
    set(LUPINE_TEST_TIMEOUT_SCALE 1)
endif()
function(lupine_scaled_timeout out base)
    math(EXPR scaled "${base} * ${LUPINE_TEST_TIMEOUT_SCALE}")
    set(${out} ${scaled} PARENT_SCOPE)
endfunction()

# Pin the codec implementation on every supported client/server platform.
file(GLOB LUPINE_ZSTD_SOURCES CONFIGURE_DEPENDS
    third_party/zstd/lib/common/*.c
    third_party/zstd/lib/compress/*.c
    third_party/zstd/lib/decompress/*.c)
add_library(lupine_zstd STATIC ${LUPINE_ZSTD_SOURCES})
set_target_properties(lupine_zstd PROPERTIES
    POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
target_include_directories(lupine_zstd PUBLIC third_party/zstd/lib)
target_compile_definitions(lupine_zstd PRIVATE
    ZSTD_DISABLE_ASM ZSTD_LEGACY_SUPPORT=0
    ZSTDLIB_VISIBLE= ZSTDERRORLIB_VISIBLE=)
if(NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    target_compile_options(lupine_zstd PRIVATE -O2)
endif()

# Accelerator-neutral wire protocol, HTTP/2, compression, and platform IPC.
add_library(lupine_rpc_core STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/rpc.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/h2.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dispatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bootstrap.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/device_stdout.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/client_bundle.cpp
)
lupine_internal_target(lupine_rpc_core)
target_include_directories(lupine_rpc_core
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${NGHTTP2_INCLUDE_DIR})
target_link_libraries(lupine_rpc_core PUBLIC
    Threads::Threads ${NGHTTP2_LIBRARY} lupine_zstd)
if(LUPINE_MANYLINUX)
    add_dependencies(lupine_rpc_core lupine_manylinux_openssl_external)
endif()
if(OpenSSL_FOUND)
    target_compile_definitions(lupine_rpc_core PUBLIC LUPINE_TLS_OPENSSL)
    target_link_libraries(lupine_rpc_core PUBLIC OpenSSL::SSL OpenSSL::Crypto)
endif()
if(WIN32)
    target_link_libraries(lupine_rpc_core PUBLIC ws2_32)
endif()

add_library(lupine_client_transport STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/transport.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/monitor_client.cpp)
lupine_internal_target(lupine_client_transport)
target_include_directories(lupine_client_transport PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lupine_client_transport PUBLIC lupine_rpc_core
    ${CMAKE_DL_LIBS})

add_library(lupine_ipc STATIC ${CMAKE_CURRENT_SOURCE_DIR}/ipc.cpp)
lupine_internal_target(lupine_ipc)
target_include_directories(lupine_ipc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lupine_ipc PUBLIC Threads::Threads)

# Client loaders (client_loader.cpp): the libcuda.so.1 and libnvidia-ml.so.1 a
# program loads when its client comes from its server. Each forwards every
# function its client exports, through stubs generated from the built client.
set(LUPINE_CLIENT_LOADERS OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|aarch64|arm64)$" AND
   (LUPINE_BUILD_CUDA OR LUPINE_BUILD_NVML))
    set(LUPINE_CLIENT_LOADERS ON)
    enable_language(ASM)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        set(LUPINE_LOADER_ARCH x86_64)
    else()
        set(LUPINE_LOADER_ARCH aarch64)
    endif()
    set(LUPINE_LOADER_DIR ${CMAKE_CURRENT_BINARY_DIR}/client-loader)
endif()

# A loader named for client, from client_loader.cpp and source, its library's
# part; name names its generated files.
function(lupine_add_client_loader target client name source)
    set(generated ${LUPINE_LOADER_DIR}/${name})
    add_custom_command(
        OUTPUT ${generated}_stubs.S ${generated}_stubs.cpp ${generated}.exports
        COMMAND ${CMAKE_COMMAND} -E make_directory ${LUPINE_LOADER_DIR}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/cmake/client_loader_stubs.py
                ${CMAKE_NM} $<TARGET_FILE:${client}> ${LUPINE_LOADER_ARCH}
                ${generated}_stubs.S ${generated}_stubs.cpp
                ${generated}.exports
        DEPENDS ${client}
                ${CMAKE_CURRENT_SOURCE_DIR}/cmake/client_loader_stubs.py
        COMMENT "Generating the ${name} client loader's stubs"
        VERBATIM)
    add_library(${target} SHARED
        ${CMAKE_CURRENT_SOURCE_DIR}/client_loader.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/client_loader_bundle.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/${source}
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/puff/puff.c
        ${generated}_stubs.S
        ${generated}_stubs.cpp)
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/puff)
    target_link_libraries(${target} PRIVATE
        lupine_client_transport Threads::Threads ${CMAKE_DL_LIBS})
    get_target_property(output ${client} OUTPUT_NAME)
    set_target_properties(${target} PROPERTIES
        OUTPUT_NAME ${output}
        VERSION 1
        SOVERSION 1
        LIBRARY_OUTPUT_DIRECTORY ${LUPINE_LOADER_DIR}
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        POSITION_INDEPENDENT_CODE ON
        LINK_DEPENDS ${generated}.exports)
    target_link_options(${target} PRIVATE
        "LINKER:--version-script=${generated}.exports")
    lupine_manylinux_client(${target})
endfunction()

if(LUPINE_BUILD_CUDA)
    add_library(lupine_cuda_checkpoint STATIC
        ${CMAKE_CURRENT_SOURCE_DIR}/checkpoint.cpp)
    set_target_properties(lupine_cuda_checkpoint PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    target_include_directories(lupine_cuda_checkpoint PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(lupine_cuda_checkpoint PUBLIC Threads::Threads)

    add_library(lupine_cuda_client SHARED
        ${CMAKE_CURRENT_SOURCE_DIR}/cache.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda_client.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda_client_rpc.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/events.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/routing.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/visible_devices.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda_client_memcpy.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_cuda_client.cpp
    )
    target_include_directories(lupine_cuda_client PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/codegen
        ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_definitions(lupine_cuda_client PRIVATE LUPINE_RPC_CLIENT)
    target_link_libraries(lupine_cuda_client PRIVATE
        lupine_client_transport lupine_cuda_checkpoint lupine_ipc
        ${CMAKE_DL_LIBS})
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_sources(lupine_cuda_client PRIVATE
            device_ioctl_client.cpp device_ioctl_proxy.cpp device_ioctl_preload.cpp)
        # shm_open/shm_unlink live in librt before glibc 2.34.
        target_link_libraries(lupine_cuda_client PRIVATE rt)
    endif()
    set_target_properties(lupine_cuda_client PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    lupine_manylinux_client(lupine_cuda_client)
    if(WIN32)
        target_compile_definitions(lupine_cuda_client PRIVATE
            LUPINE_WINDOWS_POSIX_SHIMS
            _CRT_DECLARE_NONSTDC_NAMES=0)
        target_compile_options(lupine_cuda_client PRIVATE /wd4996)
        set_target_properties(lupine_cuda_client PROPERTIES
            OUTPUT_NAME nvcuda
            PREFIX ""
            WINDOWS_EXPORT_ALL_SYMBOLS ON)
    else()
        target_compile_options(lupine_cuda_client PRIVATE
            -Wno-deprecated-declarations)
        set_target_properties(lupine_cuda_client PROPERTIES OUTPUT_NAME cuda)
        if(NOT APPLE)
            target_link_options(lupine_cuda_client PRIVATE
                "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cuda_client.exports")
            set_target_properties(lupine_cuda_client PROPERTIES
                VERSION 1
                SOVERSION 1)
        endif()
    endif()

    if(LUPINE_CLIENT_LOADERS)
        lupine_add_client_loader(lupine_cuda_loader lupine_cuda_client cuda
            client_loader_cuda.cpp)
    endif()

    # nccl.h and nvshmem_host.h include NVIDIA's cuda_runtime.h.
    add_library(lupine_cuda_runtime_headers INTERFACE)
    target_include_directories(lupine_cuda_runtime_headers INTERFACE
        ${CUDAToolkit_INCLUDE_DIRS})
    # Header-only CUDA wheels omit the compiler's host qualifier definitions.
    find_path(LUPINE_CUDA_CRT_INCLUDE_DIR crt/host_defines.h
        HINTS ${CUDAToolkit_INCLUDE_DIRS} NO_DEFAULT_PATH)
    if(NOT LUPINE_CUDA_CRT_INCLUDE_DIR)
        configure_file(host_defines_stub.h
            cuda-runtime-headers/crt/host_defines.h COPYONLY)
        target_include_directories(lupine_cuda_runtime_headers BEFORE INTERFACE
            ${CMAKE_CURRENT_BINARY_DIR}/cuda-runtime-headers)
    endif()
endif()

if(LUPINE_BUILD_CUDA AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # NCCL ships outside the toolkit, from its own packages or wheels. Point
    # LUPINE_NCCL_INCLUDE_DIR at an include directory holding nccl.h when it
    # is not beside the toolkit's headers; without one the shim is left out.
    find_path(LUPINE_NCCL_INCLUDE_DIR nccl.h
        HINTS ${CUDAToolkit_INCLUDE_DIRS} ENV NCCL_HOME
        PATH_SUFFIXES include)
    if(LUPINE_NCCL_INCLUDE_DIR)
        file(STRINGS ${LUPINE_NCCL_INCLUDE_DIR}/nccl.h
             LUPINE_NCCL_MAJOR_LINE REGEX "^#define NCCL_MAJOR ")
        string(REGEX REPLACE "^#define NCCL_MAJOR ([0-9]+).*" "\\1"
               LUPINE_NCCL_SOVERSION "${LUPINE_NCCL_MAJOR_LINE}")
        file(STRINGS ${LUPINE_NCCL_INCLUDE_DIR}/nccl.h
             LUPINE_NCCL_CODE_LINE REGEX "^#define NCCL_VERSION_CODE ")
        string(REGEX REPLACE "^#define NCCL_VERSION_CODE ([0-9]+).*" "\\1"
               LUPINE_NCCL_VERSION_CODE "${LUPINE_NCCL_CODE_LINE}")
        # 2.14.3 brings the configuration struct and ncclInProgress.
        if(LUPINE_NCCL_VERSION_CODE GREATER_EQUAL 21403)
            set(LUPINE_BUILD_NCCL ON)
        endif()
    endif()
endif()

if(LUPINE_BUILD_NCCL)
    # Named like NVIDIA's (libnccl.so.2), whose symbols carry no version node.
    # It routes by the driver shim's current context, so that is the only
    # sibling it links: a driver-only client ships it beside the program's own
    # runtime. nccl.h declares ncclResetDebugInit only for Linux builds.
    configure_file(nccl.exports.in nccl.exports @ONLY)
    add_library(lupine_nccl_client SHARED nccl_client.cpp)
    target_include_directories(lupine_nccl_client PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/codegen
        ${LUPINE_NCCL_INCLUDE_DIR})
    target_compile_definitions(lupine_nccl_client PRIVATE NCCL_OS_LINUX)
    target_link_libraries(lupine_nccl_client PRIVATE
        lupine_cuda_runtime_headers lupine_cuda_client)
    target_compile_options(lupine_nccl_client PRIVATE
        -Wno-deprecated-declarations)
    target_link_options(lupine_nccl_client PRIVATE
        "LINKER:--version-script=${CMAKE_CURRENT_BINARY_DIR}/nccl.exports")
    set_target_properties(lupine_nccl_client PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME nccl
        BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN"
        VERSION ${LUPINE_NCCL_SOVERSION}
        SOVERSION ${LUPINE_NCCL_SOVERSION})
    lupine_manylinux_client(lupine_nccl_client)
    add_custom_target(lupine_nccl DEPENDS lupine_nccl_client)
endif()

if(LUPINE_BUILD_CUDA AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # nvSHMEM is Linux-only and ships outside the toolkit, in its own package
    # or wheel, whose headers keep a directory of their own rather than sit
    # beside the toolkit's. Point LUPINE_NVSHMEM_INCLUDE_DIR or NVSHMEM_HOME at
    # them; without them the shim is left out. nvshmem_host.h arrives with the
    # release that splits the host library out, the one carrying the NVSHMEM
    # version node and the nvshmemid entry points the shim defines.
    find_path(LUPINE_NVSHMEM_INCLUDE_DIR nvshmem_host.h
        HINTS ${CUDAToolkit_INCLUDE_DIRS} ENV NVSHMEM_HOME
        PATH_SUFFIXES include)
    # find_path leaves a cached value alone, so a directory named on the
    # command line still has to carry the header.
    if(EXISTS "${LUPINE_NVSHMEM_INCLUDE_DIR}/nvshmem_host.h")
        file(STRINGS ${LUPINE_NVSHMEM_INCLUDE_DIR}/non_abi/nvshmem_version.h
             LUPINE_NVSHMEM_MAJOR_LINE
             REGEX "^#define NVSHMEM_VENDOR_MAJOR_VERSION ")
        string(REGEX REPLACE "^#define NVSHMEM_VENDOR_MAJOR_VERSION ([0-9]+).*"
               "\\1" LUPINE_NVSHMEM_SOVERSION
               "${LUPINE_NVSHMEM_MAJOR_LINE}")
        if(LUPINE_NVSHMEM_SOVERSION GREATER_EQUAL 3)
            set(LUPINE_BUILD_NVSHMEM ON)
        endif()
    endif()
endif()

if(LUPINE_BUILD_NVSHMEM)
    # Named like NVIDIA's (libnvshmem_host.so.3), with its symbols in the
    # NVSHMEM version node the library's consumers ask for. Nothing is
    # forwarded, so it links no sibling shim and the server needs no nvSHMEM.
    configure_file(nvshmem.exports.in nvshmem.exports @ONLY)
    add_library(lupine_nvshmem_client SHARED nvshmem_client.cpp)
    target_include_directories(lupine_nvshmem_client PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${LUPINE_NVSHMEM_INCLUDE_DIR})
    target_link_libraries(lupine_nvshmem_client PRIVATE
        lupine_cuda_runtime_headers)
    target_link_options(lupine_nvshmem_client PRIVATE
        "LINKER:--version-script=${CMAKE_CURRENT_BINARY_DIR}/nvshmem.exports")
    set_target_properties(lupine_nvshmem_client PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME nvshmem_host
        BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN"
        VERSION ${LUPINE_NVSHMEM_SOVERSION}
        SOVERSION ${LUPINE_NVSHMEM_SOVERSION})
    lupine_manylinux_client(lupine_nvshmem_client)
    add_custom_target(lupine_nvshmem DEPENDS lupine_nvshmem_client)
endif()

if(LUPINE_BUILD_NVML)
    add_library(lupine_nvml_client SHARED
        ${CMAKE_CURRENT_SOURCE_DIR}/nvml_client.cpp)
    target_include_directories(lupine_nvml_client PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/codegen
        ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(lupine_nvml_client PRIVATE lupine_client_transport)
    set_target_properties(lupine_nvml_client PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    lupine_manylinux_client(lupine_nvml_client)
    if(WIN32)
        target_compile_definitions(lupine_nvml_client PRIVATE
            LUPINE_WINDOWS_POSIX_SHIMS
            _CRT_DECLARE_NONSTDC_NAMES=0)
        target_compile_options(lupine_nvml_client PRIVATE /wd4996)
        set_target_properties(lupine_nvml_client PROPERTIES
            OUTPUT_NAME nvml
            PREFIX ""
            WINDOWS_EXPORT_ALL_SYMBOLS ON)
    else()
        target_compile_options(lupine_nvml_client PRIVATE
            -Wno-deprecated-declarations)
        set_target_properties(lupine_nvml_client PROPERTIES
            OUTPUT_NAME nvidia-ml)
        if(NOT APPLE)
            target_link_options(lupine_nvml_client PRIVATE
                "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/nvml.exports")
            set_target_properties(lupine_nvml_client PROPERTIES
                VERSION 1
                SOVERSION 1)
        endif()
    endif()
    add_custom_target(lupine_nvml DEPENDS lupine_nvml_client)
    if(LUPINE_CLIENT_LOADERS)
        lupine_add_client_loader(lupine_nvml_loader lupine_nvml_client nvml
            client_loader_nvml.cpp)
    endif()
endif()

if(LUPINE_CLIENT_LOADERS AND BUILD_TESTING AND TARGET lupine_cuda_loader AND
   TARGET lupine_nvml_loader)
    add_executable(client_loader_test_server
        ${CMAKE_CURRENT_SOURCE_DIR}/test/client_loader_test_server.cpp)
    target_include_directories(client_loader_test_server PRIVATE
        ${NGHTTP2_INCLUDE_DIR})
    target_link_libraries(client_loader_test_server PRIVATE lupine_rpc_core)
    add_test(NAME client_loader_test
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test/client_loader_test.py
                $<TARGET_FILE:client_loader_test_server>
                $<TARGET_FILE:lupine_cuda_loader>
                $<TARGET_FILE:lupine_cuda_client>
                $<TARGET_FILE:lupine_nvml_loader>
                $<TARGET_FILE:lupine_nvml_client>)
endif()

if(NOT WIN32 AND LUPINE_BUILD_HIP)
    add_library(lupine_hip_client SHARED
        ${CMAKE_CURRENT_SOURCE_DIR}/hip_client.cpp)
    target_include_directories(lupine_hip_client PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/codegen
        ${LUPINE_HIP_INCLUDE_DIR})
    target_compile_definitions(lupine_hip_client PRIVATE
        __HIP_PLATFORM_AMD__)
    target_link_libraries(lupine_hip_client PRIVATE lupine_client_transport)
    target_link_options(lupine_hip_client PRIVATE
        "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/hip.exports")
    set_target_properties(lupine_hip_client PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME amdhip64
        VERSION 1
        SOVERSION 1)
    # Retain Lupine's .so.1 name while satisfying binaries linked against the
    # installed ROCm SDK (for example, DT_NEEDED libamdhip64.so.7).
    file(STRINGS "${LUPINE_HIP_INCLUDE_DIR}/hip/hip_version.h"
         lupine_hip_version_line REGEX "^#define HIP_VERSION_MAJOR +[0-9]+")
    string(REGEX REPLACE ".*HIP_VERSION_MAJOR +([0-9]+).*" "\\1"
           lupine_hip_runtime_major "${lupine_hip_version_line}")
    add_custom_command(TARGET lupine_hip_client POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E create_symlink
                "$<TARGET_FILE_NAME:lupine_hip_client>"
                "$<TARGET_FILE_DIR:lupine_hip_client>/libamdhip64.so.${lupine_hip_runtime_major}")
    add_custom_target(lupine_hip DEPENDS lupine_hip_client)
endif()

if(LUPINE_BUILD_SERVER)
    if(LUPINE_BUILD_CUDA)
        add_library(lupine_cuda_server STATIC
            ${CMAKE_CURRENT_SOURCE_DIR}/server_checkpoint.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/cuda_server.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/cuda_server_memcpy.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_cuda_server.cpp
        )
        lupine_internal_target(lupine_cuda_server)
        target_include_directories(lupine_cuda_server PRIVATE
            ${CUDAToolkit_INCLUDE_DIRS})
        target_compile_definitions(lupine_cuda_server PRIVATE
            LUPINE_RPC_SERVER)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            target_sources(lupine_cuda_server PRIVATE
                device_ioctl_server.cpp)
        endif()
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND LUPINE_BUILD_NVML)
            target_compile_definitions(lupine_cuda_server PRIVATE
                LUPINE_MONITORING_ENABLED)
        endif()
        if(MSVC)
            target_compile_options(lupine_cuda_server PRIVATE /wd4996)
        else()
            target_compile_options(lupine_cuda_server PRIVATE
                -Wno-deprecated-declarations)
        endif()
        target_link_libraries(lupine_cuda_server PRIVATE
            lupine_rpc_core lupine_cuda_checkpoint lupine_ipc
            lupine_cuda_smemcpy_module CUDA::cuda_driver)

        if(LUPINE_BUILD_NCCL)
            add_library(lupine_nccl_server STATIC
                ${CMAKE_CURRENT_SOURCE_DIR}/nccl_server.cpp)
            lupine_internal_target(lupine_nccl_server)
            target_compile_definitions(lupine_nccl_server PRIVATE NCCL_OS_LINUX)
            target_include_directories(lupine_nccl_server PRIVATE
                ${CUDAToolkit_INCLUDE_DIRS} ${LUPINE_NCCL_INCLUDE_DIR})
            target_link_libraries(lupine_nccl_server PRIVATE
                lupine_rpc_core ${CMAKE_DL_LIBS})
        endif()

    endif()

    if(LUPINE_BUILD_NVML)
        add_library(lupine_nvml_server STATIC
            ${CMAKE_CURRENT_SOURCE_DIR}/nvml_server.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/nvml_runtime.cpp)
        lupine_internal_target(lupine_nvml_server)
        target_include_directories(lupine_nvml_server PRIVATE
            ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(lupine_nvml_server PRIVATE lupine_rpc_core)
    endif()

    if(LUPINE_BUILD_HIP)
        add_library(lupine_hip_server STATIC
            ${CMAKE_CURRENT_SOURCE_DIR}/hip_server.cpp)
        lupine_internal_target(lupine_hip_server)
        target_include_directories(lupine_hip_server PRIVATE
            ${LUPINE_HIP_INCLUDE_DIR})
        target_compile_definitions(lupine_hip_server PRIVATE
            __HIP_PLATFORM_AMD__)
        target_link_libraries(lupine_hip_server PRIVATE lupine_rpc_core)
    endif()

    add_library(lupine_server_runtime OBJECT
        ${CMAKE_CURRENT_SOURCE_DIR}/server.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/codegen/registry.cpp)
    lupine_internal_target(lupine_server_runtime)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND LUPINE_BUILD_CUDA AND
       LUPINE_BUILD_NVML)
        target_sources(lupine_server_runtime PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/monitor_server.cpp)
        target_compile_definitions(lupine_server_runtime PRIVATE
            LUPINE_MONITORING_ENABLED)
    endif()
    target_include_directories(lupine_server_runtime PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/codegen
        ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(lupine_server_runtime PRIVATE
        lupine_rpc_core lupine_ipc ${CMAKE_DL_LIBS})
    if(LUPINE_CLIENT_BUNDLE_INPUT)
        if(NOT IS_DIRECTORY "${LUPINE_CLIENT_BUNDLE_INPUT}")
            message(FATAL_ERROR
                "LUPINE_CLIENT_BUNDLE_INPUT is not a directory: ${LUPINE_CLIENT_BUNDLE_INPUT}")
        endif()
        find_program(UV_EXECUTABLE uv REQUIRED)
        set(LUPINE_CLIENT_BUNDLE_GENERATED_DIR
            ${CMAKE_CURRENT_BINARY_DIR}/client-bundles)

        # A bundle carries the driver, NVML and, where the platform builds
        # them, the NCCL and nvSHMEM shims, which cannot work through the
        # driver by itself. The NCCL and nvSHMEM majors move independently of
        # the toolkit's, so their names come from the directory; only the two
        # every client must have are required.
        function(lupine_embed_client_bundle tag platforms)
            set(input_dir
                ${LUPINE_CLIENT_BUNDLE_INPUT}/lupine-client-${tag})
            file(GLOB staged RELATIVE ${input_dir}
                ${input_dir}/libcuda.so.* ${input_dir}/libnvidia-ml.so.*
                ${input_dir}/libnccl.so.* ${input_dir}/libnvshmem_host.so.*
                ${input_dir}/libcuda.dylib ${input_dir}/libnvidia-ml.dylib
                ${input_dir}/nvcuda.dll ${input_dir}/nvml.dll)
            list(SORT staged)
            set(files ${staged})
            foreach(required IN LISTS ARGN)
                if(NOT required IN_LIST files)
                    message(FATAL_ERROR
                        "${tag} client bundle is missing ${required} in ${input_dir}")
                endif()
            endforeach()
            set(output_dir ${LUPINE_CLIENT_BUNDLE_GENERATED_DIR}/${tag})
            set(archive ${output_dir}/client.zip)
            set(source ${LUPINE_CLIENT_BUNDLE_GENERATED_DIR}/${tag}.cpp)
            string(REPLACE "-" "_" symbol ${tag})
            set(inputs)
            foreach(file IN LISTS files)
                list(APPEND inputs ${input_dir}/${file})
            endforeach()
            add_custom_command(
                OUTPUT ${source}
                BYPRODUCTS ${archive}
                COMMAND ${UV_EXECUTABLE} run --script
                        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/bundle_codegen.py
                        ${input_dir} ${archive} "${platforms}"
                        lupine_embedded_client_bundle_${symbol} ${source} ${files}
                DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/cmake/bundle_codegen.py
                        ${inputs}
                COMMENT "Embedding ${tag} client bundle"
                VERBATIM)
            target_sources(lupine_server_runtime PRIVATE ${source})
        endfunction()

        lupine_embed_client_bundle(linux-x86_64 "linux/amd64"
            libcuda.so.1 libnvidia-ml.so.1)
        lupine_embed_client_bundle(linux-aarch64 "linux/arm64"
            libcuda.so.1 libnvidia-ml.so.1)
        # Serve the ARM64 driver built at this server revision. CUDA runtimes
        # belong to the application and must never enter the driver bundle.
        if(EXISTS ${LUPINE_CLIENT_BUNDLE_INPUT}/lupine-client-macosx-arm64/libcuda.dylib)
            lupine_embed_client_bundle(macosx-universal2 "macos/amd64"
                libcuda.dylib libnvidia-ml.dylib)
            lupine_embed_client_bundle(macosx-arm64 "macos/arm64"
                libcuda.dylib libnvidia-ml.dylib)
            target_compile_definitions(lupine_server_runtime PRIVATE
                LUPINE_EMBED_MACOS_ARM64_CLIENT)
        else()
            lupine_embed_client_bundle(macosx-universal2 "macos/amd64;macos/arm64"
                libcuda.dylib libnvidia-ml.dylib)
        endif()
        lupine_embed_client_bundle(win-amd64 "windows/amd64"
            nvcuda.dll nvml.dll)
        lupine_embed_client_bundle(win-arm64 "windows/arm64"
            nvcuda.dll nvml.dll)
        target_compile_definitions(lupine_server_runtime PRIVATE
            LUPINE_EMBED_CLIENT_BUNDLES)
        message(STATUS
            "Embedding server client bundles from: ${LUPINE_CLIENT_BUNDLE_INPUT}")
    endif()
    if(LUPINE_BUILD_CUDA)
        target_compile_definitions(lupine_server_runtime PRIVATE
            LUPINE_BUILD_CUDA_BACKEND
            LUPINE_RPC_SERVER
            LUPINE_BACKEND_VERSION="${CUDAToolkit_VERSION}")
        target_link_libraries(lupine_server_runtime PRIVATE lupine_cuda_server)
        if(LUPINE_BUILD_NCCL)
            target_compile_definitions(lupine_server_runtime PRIVATE
                LUPINE_BUILD_NCCL_BACKEND NCCL_OS_LINUX)
            target_include_directories(lupine_server_runtime PRIVATE
                ${LUPINE_NCCL_INCLUDE_DIR})
            target_link_libraries(lupine_server_runtime PRIVATE
                lupine_nccl_server)
        endif()
    endif()
    if(LUPINE_BUILD_NVML)
        target_compile_definitions(lupine_server_runtime PRIVATE
            LUPINE_BUILD_NVML_BACKEND)
        target_link_libraries(lupine_server_runtime PRIVATE lupine_nvml_server)
    endif()
    if(LUPINE_BUILD_HIP)
        target_compile_definitions(lupine_server_runtime PRIVATE
            LUPINE_BUILD_HIP_BACKEND)
        target_link_libraries(lupine_server_runtime PRIVATE lupine_hip_server)
    endif()
    add_executable(lupine_driver_server ${CMAKE_CURRENT_SOURCE_DIR}/server_main.cpp)
    target_link_libraries(lupine_driver_server PRIVATE lupine_server_runtime)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_library(lupine_server SHARED)
        target_link_libraries(lupine_server PRIVATE lupine_server_runtime)
        set_target_properties(lupine_server PROPERTIES OUTPUT_NAME lupine-server)
        add_dependencies(lupine_driver_server lupine_server)
    endif()

endif()

# Tests that build wherever the project does. The Linux-only block below leans
# on socketpair(), MAP_FIXED_NOREPLACE and memfd_create(); anything free of
# those belongs here instead, so it covers every platform the client ships for.
if(BUILD_TESTING)
    if(APPLE)
        add_library(macos_library_profile_fixture SHARED macos_library_profile_fixture.cpp)
        add_library(macos_library_profile_other SHARED macos_library_profile_fixture.cpp)
        target_compile_definitions(macos_library_profile_other PRIVATE PROFILE_VARIANT=2)
        add_executable(macos_library_profile_test macos_library_profile_test.cpp)
        lupine_apply_sanitizer(macos_library_profile_test)
        foreach(mode record replay)
            add_test(NAME macos_library_profile_${mode}
                COMMAND macos_library_profile_test ${mode}
                    ${CMAKE_CURRENT_BINARY_DIR}/macos-library-profile.bin
                    $<TARGET_FILE:macos_library_profile_fixture>
                    $<TARGET_FILE:macos_library_profile_other>)
        endforeach()
        set_tests_properties(macos_library_profile_record PROPERTIES FIXTURES_SETUP macos_profile)
        set_tests_properties(macos_library_profile_replay PROPERTIES FIXTURES_REQUIRED macos_profile)
    endif()
    add_executable(late_trace_test late_trace_test.cpp)
    target_link_libraries(late_trace_test PRIVATE Threads::Threads)
    lupine_apply_sanitizer(late_trace_test)
    add_test(NAME late_trace_test COMMAND late_trace_test
        ${CMAKE_CURRENT_BINARY_DIR}/late-trace.log)

    if(LUPINE_BUILD_CUDA)
        add_executable(managed_advice_test managed_advice_test.cpp)
        target_include_directories(managed_advice_test PRIVATE
            ${CUDAToolkit_INCLUDE_DIRS})
        lupine_apply_sanitizer(managed_advice_test)
        add_test(NAME managed_advice_test COMMAND managed_advice_test)
    endif()

    add_executable(fatbin_filter_test fatbin_filter_test.cpp)
    lupine_apply_sanitizer(fatbin_filter_test)
    add_test(NAME fatbin_filter_test COMMAND fatbin_filter_test)

    if(LUPINE_BUILD_CUDA)
        add_executable(deviceptr_allocations_test
            ${CMAKE_CURRENT_SOURCE_DIR}/deviceptr_allocations_test.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/cache.cpp)
        target_include_directories(deviceptr_allocations_test PRIVATE
            ${CUDAToolkit_INCLUDE_DIRS})
        lupine_apply_sanitizer(deviceptr_allocations_test)
        add_test(NAME deviceptr_allocations_test COMMAND deviceptr_allocations_test)
    endif()

    add_executable(transport_test
        ${CMAKE_CURRENT_SOURCE_DIR}/transport_test.cpp)
    target_link_libraries(transport_test PRIVATE lupine_client_transport)
    if(NOT WIN32)
        add_library(transport_test_connection MODULE
            ${CMAKE_CURRENT_SOURCE_DIR}/transport_test_connection.cpp)
        target_include_directories(transport_test_connection PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR})
        add_dependencies(transport_test transport_test_connection)
        target_compile_definitions(transport_test PRIVATE
            LUPINE_TEST_CONNECTION_LIBRARY="$<TARGET_FILE:transport_test_connection>")
    endif()
    lupine_apply_sanitizer(transport_test)
    add_test(NAME transport_test COMMAND transport_test)

    add_executable(visible_devices_test
        ${CMAKE_CURRENT_SOURCE_DIR}/visible_devices_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/visible_devices.cpp)
    target_include_directories(visible_devices_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR})
    lupine_apply_sanitizer(visible_devices_test)
    add_test(NAME visible_devices_test COMMAND visible_devices_test)


    add_executable(checkpoint_test
        ${CMAKE_CURRENT_SOURCE_DIR}/checkpoint.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/checkpoint_test.cpp)
    target_include_directories(checkpoint_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(checkpoint_test PRIVATE Threads::Threads)
    lupine_apply_sanitizer(checkpoint_test)

    add_test(NAME checkpoint_test COMMAND checkpoint_test)
    lupine_scaled_timeout(ckpt_timeout 10)
    set_tests_properties(checkpoint_test PROPERTIES TIMEOUT ${ckpt_timeout})

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND LUPINE_BUILD_CUDA AND LUPINE_BUILD_NVML)
        add_executable(monitor_server_test monitor_server_test.cpp nvml_runtime.cpp)
        target_compile_definitions(monitor_server_test PRIVATE LUPINE_MONITORING_ENABLED)
        target_include_directories(monitor_server_test PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(monitor_server_test PRIVATE lupine_rpc_core ${CMAKE_DL_LIBS})
        lupine_apply_sanitizer(monitor_server_test)
        add_test(NAME monitor_server_test COMMAND monitor_server_test)
    endif()

    add_executable(h2_test
        ${CMAKE_CURRENT_SOURCE_DIR}/h2_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/monitor_client.cpp)
    target_include_directories(h2_test PRIVATE ${NGHTTP2_INCLUDE_DIR})
    if(CUDAToolkit_VERSION)
        target_compile_definitions(h2_test PRIVATE
            LUPINE_CUDA_VERSION="${CUDAToolkit_VERSION}")
    else()
        target_compile_definitions(h2_test PRIVATE
            LUPINE_CUDA_VERSION="core-only-test")
    endif()
    target_link_libraries(h2_test PRIVATE lupine_rpc_core)
    lupine_apply_sanitizer(h2_test)
    add_test(NAME h2_test COMMAND h2_test)
    lupine_scaled_timeout(h2_timeout 60)
    set_tests_properties(h2_test PROPERTIES TIMEOUT ${h2_timeout})
endif()

# Uses Unix socketpair().
if(BUILD_TESTING AND NOT WIN32)
    add_executable(dispatch_test ${CMAKE_CURRENT_SOURCE_DIR}/dispatch_test.cpp)
    target_link_libraries(dispatch_test PRIVATE lupine_rpc_core)
    lupine_apply_sanitizer(dispatch_test)
    add_test(NAME dispatch_test COMMAND dispatch_test)
    lupine_scaled_timeout(dispatch_timeout 30)
    set_tests_properties(dispatch_test PROPERTIES TIMEOUT ${dispatch_timeout})
endif()

# Linux-only, not merely Unix: these pair sockets with socketpair(), place
# mappings with MAP_FIXED_NOREPLACE and back them with memfd_create(), none of
# which macOS has. Portable tests belong in the block above.
if(BUILD_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(device_ioctl_proxy_test device_ioctl_proxy_test.cpp
        device_ioctl_proxy.cpp device_ioctl_preload.cpp)
    target_link_libraries(device_ioctl_proxy_test PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    lupine_apply_sanitizer(device_ioctl_proxy_test)
    add_test(NAME device_ioctl_proxy_test COMMAND device_ioctl_proxy_test)

    if(LUPINE_BUILD_CUDA)
        add_executable(device_ioctl_rpc_test device_ioctl_rpc_test.cpp
            device_ioctl_client.cpp device_ioctl_proxy.cpp
            device_ioctl_server.cpp)
        target_include_directories(device_ioctl_rpc_test PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(device_ioctl_rpc_test PRIVATE lupine_rpc_core)
        lupine_apply_sanitizer(device_ioctl_rpc_test)
        add_test(NAME device_ioctl_rpc_test COMMAND device_ioctl_rpc_test)
        set_tests_properties(device_ioctl_rpc_test PROPERTIES TIMEOUT 15)
        add_executable(events_test
            ${CMAKE_CURRENT_SOURCE_DIR}/events.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/events_test.cpp)
        target_include_directories(events_test PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(events_test PRIVATE Threads::Threads)
        lupine_apply_sanitizer(events_test)
    endif()

    add_executable(ipc_test ${CMAKE_CURRENT_SOURCE_DIR}/ipc_test.cpp)
    target_link_libraries(ipc_test PRIVATE lupine_ipc)
    lupine_apply_sanitizer(ipc_test)

    add_library(test_lupinecr_provider SHARED
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_checkpoint_provider.c)
    target_include_directories(test_lupinecr_provider PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(test_lupinecr_provider PROPERTIES
        PREFIX ""
        OUTPUT_NAME "test-lupinecr-provider")

    add_executable(server_checkpoint_test
        ${CMAKE_CURRENT_SOURCE_DIR}/checkpoint.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/server_checkpoint.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_server_checkpoint.cpp)
    target_include_directories(server_checkpoint_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(server_checkpoint_test PRIVATE
        ${CMAKE_DL_LIBS} Threads::Threads)
    lupine_apply_sanitizer(server_checkpoint_test)

    if(TARGET events_test)
        add_test(NAME events_test COMMAND events_test)
        lupine_scaled_timeout(events_timeout 10)
        set_tests_properties(events_test PROPERTIES TIMEOUT ${events_timeout})
    endif()
    add_test(NAME ipc_test COMMAND ipc_test)
    lupine_scaled_timeout(ipc_timeout 10)
    set_tests_properties(ipc_test PROPERTIES TIMEOUT ${ipc_timeout})
    add_test(NAME server_checkpoint_test
        COMMAND server_checkpoint_test
                $<TARGET_FILE:test_lupinecr_provider> present)
    lupine_scaled_timeout(sckpt_timeout 10)
    set_tests_properties(server_checkpoint_test PROPERTIES
        TIMEOUT ${sckpt_timeout})
    add_test(NAME server_checkpoint_missing_provider_test
        COMMAND server_checkpoint_test
                ${CMAKE_CURRENT_BINARY_DIR}/missing-liblupinecr.so missing)
    set_tests_properties(server_checkpoint_missing_provider_test PROPERTIES
        TIMEOUT ${sckpt_timeout})

    if(TARGET lupine_server)
        add_test(NAME server_library_test COMMAND python3
            ${CMAKE_CURRENT_SOURCE_DIR}/test/test_server_library.py
            $<TARGET_FILE:lupine_server>)
        set_tests_properties(server_library_test PROPERTIES
            TIMEOUT 10 SKIP_RETURN_CODE 77)
    endif()

    if(TARGET lupine_driver_server AND LUPINE_BUILD_CUDA)
        add_executable(server_sigterm_test
            ${CMAKE_CURRENT_SOURCE_DIR}/test/test_server_sigterm.cpp)
        target_link_libraries(server_sigterm_test PRIVATE Threads::Threads)
        add_test(NAME server_sigterm_test
            COMMAND server_sigterm_test $<TARGET_FILE:lupine_driver_server>)
        set_tests_properties(server_sigterm_test PROPERTIES
            TIMEOUT 10 SKIP_RETURN_CODE 77)
        if(TARGET lupine_cuda_server)
            add_test(NAME server_sigterm_provider_test
                COMMAND server_sigterm_test
                        $<TARGET_FILE:lupine_driver_server>
                        $<TARGET_FILE:test_lupinecr_provider>)
            set_tests_properties(server_sigterm_provider_test PROPERTIES
                TIMEOUT 10 SKIP_RETURN_CODE 77)
        endif()
    endif()

    if(TARGET lupine_hip_client)
        add_test(NAME hip_exports
            COMMAND bash -c
                "nm -D \"$<TARGET_FILE:lupine_hip_client>\" | grep -q ' T hipMalloc$' && nm -D \"$<TARGET_FILE:lupine_hip_client>\" | grep -q ' T hipMemcpyHtoD$' && nm -D \"$<TARGET_FILE:lupine_hip_client>\" | grep -q ' T hipStreamCreate$' && nm -D \"$<TARGET_FILE:lupine_hip_client>\" | grep -q ' T hipGraphLaunch$' && nm -D \"$<TARGET_FILE:lupine_hip_client>\" | grep -q ' T hipChooseDevice$'")
    endif()

    if(TARGET lupine_nccl_client)
        add_test(NAME nccl_exports
            COMMAND bash -c
                "nm -D \"$<TARGET_FILE:lupine_nccl_client>\" | grep -q ' T ncclAllReduce$' && nm -D \"$<TARGET_FILE:lupine_nccl_client>\" | grep -q ' T pncclAllReduce$' && nm -D \"$<TARGET_FILE:lupine_nccl_client>\" | grep -q ' T ncclGroupEnd$' && nm -D \"$<TARGET_FILE:lupine_nccl_client>\" | grep -q ' T ncclCommInitRank$'")
    endif()

    if(TARGET lupine_nvshmem_client)
        # The twenty entry points PyTorch's libtorch_nvshmem.so resolves at
        # load time, each one in the NVSHMEM version node its reference names.
        add_test(NAME nvshmem_exports
            COMMAND bash -c
                "nm -D \"$<TARGET_FILE:lupine_nvshmem_client>\" | grep -cE ' T (nvshmem_free|nvshmem_info_get_version|nvshmem_init|nvshmem_malloc|nvshmem_ptr|nvshmem_team_n_pes|nvshmem_team_split_strided|nvshmemid_hostlib_finalize|nvshmemid_hostlib_init_attr|nvshmemid_init_status|nvshmemx_alltoallmem_on_stream|nvshmemx_broadcastmem_on_stream|nvshmemx_cumodule_init|nvshmemx_get_uniqueid|nvshmemx_getmem_on_stream|nvshmemx_mc_ptr|nvshmemx_putmem_on_stream|nvshmemx_putmem_signal_on_stream|nvshmemx_set_attr_uniqueid_args|nvshmemx_signal_wait_until_on_stream)@@NVSHMEM$' | grep -qx 20")
    endif()

    if(TARGET lupine_nvml_client)
        add_test(NAME nvml_ecc_exports
            COMMAND bash -c
                "nm -D \"$<TARGET_FILE:lupine_nvml_client>\" | grep -q nvmlDeviceGetTotalEccErrors && nm -D \"$<TARGET_FILE:lupine_nvml_client>\" | grep -q nvmlDeviceGetDetailedEccErrors && nm -D \"$<TARGET_FILE:lupine_nvml_client>\" | grep -q nvmlDeviceGetMemoryErrorCounter && nm -D \"$<TARGET_FILE:lupine_nvml_client>\" | grep -q nvmlDeviceGetCudaComputeCapability")
    endif()
endif()

message(STATUS "RPC core target: lupine_rpc_core")
message(STATUS "Client TLS (OpenSSL): ${OpenSSL_FOUND}")
if(TARGET lupine_cuda_client)
    message(STATUS "Building CUDA client: lupine_cuda_client (libcuda.so.1)")
endif()
if(TARGET lupine_nccl_client)
    message(STATUS
        "Building NCCL client: lupine_nccl_client (libnccl.so.${LUPINE_NCCL_SOVERSION})")
endif()
if(TARGET lupine_nvshmem_client)
    message(STATUS
        "Building nvSHMEM client: lupine_nvshmem_client (libnvshmem_host.so.${LUPINE_NVSHMEM_SOVERSION}, load-only)")
endif()
if(TARGET lupine_nvml_client)
    message(STATUS
        "Building NVML client: lupine_nvml_client (libnvidia-ml.so.1)")
endif()
if(TARGET lupine_hip_client)
    message(STATUS "Building HIP client: lupine_hip_client (libamdhip64.so.1)")
endif()
if(TARGET lupine_driver_server)
    message(STATUS "Building server: lupine_driver_server")
endif()
