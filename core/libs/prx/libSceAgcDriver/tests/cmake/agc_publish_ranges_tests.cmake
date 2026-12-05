add_test_executable(agc_publish_ranges_tests EXCLUDE_FROM_ALL
        tests/PublishRanges.cpp
        Graphics/src/PublishRanges.cpp
)
target_include_directories(agc_publish_ranges_tests PRIVATE ${LIBS_INCLUDE_DIR})
target_link_libraries(agc_publish_ranges_tests PRIVATE libc ${CMAKE_DL_LIBS})
set_target_properties(agc_publish_ranges_tests PROPERTIES CXX_EXTENSIONS OFF)
configure_windows_unwind(agc_publish_ranges_tests)

if(BUILD_TESTING)
    set_target_properties(agc_publish_ranges_tests PROPERTIES EXCLUDE_FROM_ALL OFF)
    add_test(NAME agc_publish_ranges COMMAND agc_publish_ranges_tests)
    if(WIN32)
        set_tests_properties(agc_publish_ranges PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
