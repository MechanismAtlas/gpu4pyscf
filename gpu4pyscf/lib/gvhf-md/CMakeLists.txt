set(GPU_SRCS
  md_contract_j.cu unrolled_md_j.cu unrolled_md_j_4dm.cu
  md_j_driver.cu md_pairdata.c
  contract_int3c2e.cu
  pbc_md_contract_j.cu
  contract_Et.cu
)

if(NOT USE_SYCL)
  list(APPEND GPU_SRCS md_indices.cu)
endif()

add_library(gvhf_md SHARED ${GPU_SRCS})

set_target_properties(gvhf_md PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR})

if(NOT USE_SYCL)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --ptxas-options=-v")
  set_target_properties(gvhf_md PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

target_link_libraries(gvhf_md PRIVATE OpenMP::OpenMP_C)
gpu4pyscf_configure_gpu_target(gvhf_md)
if(USE_SYCL AND SYCL_ARCHITECTURES MATCHES "pvc")
  target_compile_options(gvhf_md PRIVATE -fsycl-default-sub-group-size=16)
  target_compile_definitions(gvhf_md PRIVATE WARP_SIZE=16)
endif()
