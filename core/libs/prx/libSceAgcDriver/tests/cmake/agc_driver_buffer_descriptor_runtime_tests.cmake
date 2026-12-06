target_include_directories(agc_driver_buffer_descriptor_runtime_tests PRIVATE $<TARGET_PROPERTY:shader_recompiler_agc_driver,INTERFACE_INCLUDE_DIRECTORIES>)
add_test(NAME agc_driver_buffer_descriptor_runtime_runtime_specialization COMMAND agc_driver_buffer_descriptor_runtime_tests --runtime-specialization)
set_tests_properties(agc_driver_buffer_descriptor_runtime_runtime_specialization PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
if(WIN32)
    set_tests_properties(agc_driver_buffer_descriptor_runtime_runtime_specialization PROPERTIES ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
endif()
add_test(NAME agc_driver_buffer_descriptor_runtime_learned_runtime_buffers COMMAND agc_driver_buffer_descriptor_runtime_tests --learned-runtime-buffers)
set_tests_properties(agc_driver_buffer_descriptor_runtime_learned_runtime_buffers PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
if(WIN32)
    set_tests_properties(agc_driver_buffer_descriptor_runtime_learned_runtime_buffers PROPERTIES ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
endif()
add_test(NAME agc_driver_buffer_descriptor_runtime_learned_runtime_images COMMAND agc_driver_buffer_descriptor_runtime_tests --learned-runtime-images)
set_tests_properties(agc_driver_buffer_descriptor_runtime_learned_runtime_images PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
if(WIN32)
    set_tests_properties(agc_driver_buffer_descriptor_runtime_learned_runtime_images PROPERTIES ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
endif()
