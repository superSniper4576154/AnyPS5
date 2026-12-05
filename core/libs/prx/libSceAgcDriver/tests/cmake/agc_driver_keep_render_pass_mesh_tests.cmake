if(TARGET agc_driver_keep_render_pass_mesh_tests)
    add_test(NAME agc_driver_keep_render_pass_mesh_gpu COMMAND agc_driver_keep_render_pass_mesh_tests --gpu)
    set_tests_properties(agc_driver_keep_render_pass_mesh_gpu PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_keep_render_pass_mesh_gpu PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
