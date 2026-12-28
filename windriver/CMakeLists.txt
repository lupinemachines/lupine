add_library(lupine_windriver_core STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/core/util.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/sha256.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/json_util.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/config.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/manifest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/coexistence.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/installer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/device_lifecycle.cpp
)
lupine_internal_target(lupine_windriver_core)
target_include_directories(lupine_windriver_core PUBLIC
    ${CMAKE_SOURCE_DIR}
)
if(WIN32)
    target_link_libraries(lupine_windriver_core PUBLIC
        advapi32 bcrypt version rstrtmgr
    )
endif()

add_library(lupine_windriver_device STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/device/swdevice_backend.cpp
)
lupine_internal_target(lupine_windriver_device)
target_include_directories(lupine_windriver_device PUBLIC
    ${CMAKE_SOURCE_DIR}
)
target_link_libraries(lupine_windriver_device PUBLIC
    lupine_windriver_core
    lupine_rpc_core
)
if(WIN32)
    target_link_libraries(lupine_windriver_device PUBLIC
        cfgmgr32 swdevice advapi32
    )
endif()

add_executable(lupine_windriver
    ${CMAKE_CURRENT_SOURCE_DIR}/cli/main.cpp
)
set_target_properties(lupine_windriver PROPERTIES
    OUTPUT_NAME lupine-windriver
)
target_include_directories(lupine_windriver PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(lupine_windriver PRIVATE
    lupine_windriver_device
    lupine_windriver_core
    ${CMAKE_DL_LIBS}
)

if(WIN32)
    add_executable(lupine_windriver_svc
        ${CMAKE_CURRENT_SOURCE_DIR}/device/service_main.cpp
    )
    set_target_properties(lupine_windriver_svc PROPERTIES
        OUTPUT_NAME lupine-windriver-svc
    )
    target_include_directories(lupine_windriver_svc PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(lupine_windriver_svc PRIVATE
        lupine_windriver_device
        lupine_windriver_core
        advapi32 cfgmgr32
    )

    add_executable(test_runtime_api
        ${CMAKE_CURRENT_SOURCE_DIR}/e2e/test_runtime_api.cpp
    )
    target_include_directories(test_runtime_api PRIVATE ${CMAKE_SOURCE_DIR})
endif()

if(BUILD_TESTING)
    foreach(test_name
        windriver_config_test
        windriver_manifest_test
        windriver_installer_test
        windriver_device_lifecycle_test
    )
        add_executable(${test_name}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/${test_name}.cpp
        )
        target_include_directories(${test_name} PRIVATE ${CMAKE_SOURCE_DIR})
        target_link_libraries(${test_name} PRIVATE
            lupine_windriver_core
            Threads::Threads
        )
        lupine_apply_sanitizer(${test_name})
        add_test(NAME ${test_name} COMMAND ${test_name})
        lupine_scaled_timeout(${test_name}_timeout 30)
        set_tests_properties(${test_name} PROPERTIES
            TIMEOUT ${${test_name}_timeout}
        )
    endforeach()
endif()
