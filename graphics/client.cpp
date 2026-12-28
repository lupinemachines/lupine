#include "client.h"
#include "gl_context.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

namespace graphics {
namespace {
struct texture_format {
  GLenum internal_format;
  CUarray_format array_format;
  unsigned int channels;
  GLenum transfer_format;
  GLenum transfer_type;
  size_t pixel_bytes;
};

#include "gen_formats.inc"

std::mutex staged_mutex;

struct level_extent {
  unsigned int index;
  size_t width, height, slices;
  size_t offset, slice_bytes;
};

struct staged_resource {
  GLuint name;
  GLenum target;
  unsigned int map_flags;
  bool mapped = false;
  bool transferring = false;
  bool copy_only = false;
  CUdeviceptr device = 0;
  size_t size = 0;
  const texture_format *format = nullptr;
  unsigned int mip_levels = 0;
  std::vector<CUmipmappedArray> layers;
  // Only levels with GL storage occupy space in the flat host buffer.
  std::vector<level_extent> levels;
};

std::unordered_map<CUgraphicsResource, std::unique_ptr<staged_resource>> &
staged_resources() {
  static auto *resources =
      new std::unordered_map<CUgraphicsResource,
                             std::unique_ptr<staged_resource>>();
  return *resources;
}

staged_resource *find_staged(CUgraphicsResource resource) {
  auto &resources = staged_resources();
  auto it = resources.find(resource);
  return it != resources.end() ? it->second.get() : nullptr;
}

void release_storage(staged_resource &staged) {
  for (CUmipmappedArray layer : staged.layers)
    cuMipmappedArrayDestroy(layer);
  if (staged.device != 0)
    cuMemFree(staged.device);
}

// The texture's GL target for one layer: a cube map is read and written face
// by face.
GLenum layer_target(const staged_resource &staged, size_t layer) {
  return staged.target == GL_TEXTURE_CUBE_MAP
             ? static_cast<GLenum>(GL_TEXTURE_CUBE_MAP_POSITIVE_X + layer)
             : staged.target;
}

CUresult transfer_gl(const gl_api &gl, const staged_resource &r,
                     unsigned char *host, bool read) {
  gl_scope scope(gl, r.target, r.name);
  if (!r.format) {
    if (read)
      gl.GetBufferSubData(GL_ARRAY_BUFFER, 0, r.size, host);
    else if (r.copy_only)
      copy_to_buffer(gl, r.size, host);
    else
      gl.BufferSubData(GL_ARRAY_BUFFER, 0, r.size, host);
    return scope.ok() ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
  }

  pixel_transfer pixels(gl, read);
  if (!scope.ok())
    return CUDA_ERROR_UNKNOWN;
  const auto format = r.format->transfer_format;
  const auto type = r.format->transfer_type;
  for (const auto &extent : r.levels) {
    const auto level = extent.index;
    // GL transfers array and volume slices together, cube faces separately.
    const size_t faces = r.target == GL_TEXTURE_CUBE_MAP ? 6 : 1;
    for (size_t face = 0; face < faces; ++face) {
      auto target = layer_target(r, face);
      auto *data = host + extent.offset + face * extent.slice_bytes;
      if (read) {
        // glGetTexImage has no size argument. A redefined level or a
        // mismatched cube face must never overflow the registered extent.
        GLint w = 0, h = 0, d = 0;
        gl.GetTexLevelParameteriv(target, level, GL_TEXTURE_WIDTH, &w);
        gl.GetTexLevelParameteriv(target, level, GL_TEXTURE_HEIGHT, &h);
        gl.GetTexLevelParameteriv(target, level, GL_TEXTURE_DEPTH, &d);
        if (!scope.ok() || size_t(w) != extent.width ||
            size_t(h) != extent.height || size_t(d) != extent.slices / faces)
          return CUDA_ERROR_INVALID_VALUE;
        gl.GetTexImage(target, level, format, type, data);
      } else if (target == GL_TEXTURE_3D || target == GL_TEXTURE_2D_ARRAY)
        gl.TexSubImage3D(target, level, 0, 0, 0, extent.width, extent.height,
                         extent.slices, format, type, data);
      else
        gl.TexSubImage2D(target, level, 0, 0, extent.width, extent.height,
                         format, type, data);
    }
  }
  return scope.ok() ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
}

CUresult transfer_cuda(const staged_resource &r, unsigned char *host,
                       CUstream stream, bool upload) {
  if (!r.format) {
    return upload ? cuMemcpyHtoDAsync(r.device, host, r.size, stream)
                  : cuMemcpyDtoHAsync(host, r.device, r.size, stream);
  }
  for (const auto &extent : r.levels) {
    const auto level = extent.index;
    for (size_t layer = 0; layer < r.layers.size(); ++layer) {
      CUarray array = nullptr;
      CUresult result =
          cuMipmappedArrayGetLevel(&array, r.layers[layer], level);
      if (result != CUDA_SUCCESS)
        return result;
      auto *data = host + extent.offset + layer * extent.slice_bytes;
      CUDA_MEMCPY3D copy = {};
      copy.WidthInBytes = extent.width * r.format->pixel_bytes;
      copy.Height = extent.height;
      copy.Depth = r.target == GL_TEXTURE_3D ? extent.slices : 1;
      copy.srcMemoryType = upload ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_ARRAY;
      copy.dstMemoryType = upload ? CU_MEMORYTYPE_ARRAY : CU_MEMORYTYPE_HOST;
      (upload ? copy.dstArray : copy.srcArray) = array;
      (upload ? copy.srcPitch : copy.dstPitch) = copy.WidthInBytes;
      (upload ? copy.srcHeight : copy.dstHeight) = copy.Height;
      if (upload)
        copy.srcHost = data;
      else
        copy.dstHost = data;
      result = cuMemcpy3DAsync(&copy, stream);
      if (result != CUDA_SUCCESS)
        return result;
    }
  }
  return CUDA_SUCCESS;
}

CUresult allocate_buffer(const gl_api &gl, staged_resource &r) {
  if (!gl.IsBuffer(r.name))
    return CUDA_ERROR_INVALID_HANDLE;
  gl_scope scope(gl, GL_ARRAY_BUFFER, r.name);
  GLint64 size = 0;
  if (gl.GetBufferParameteri64v && supports(gl, 3, 2))
    gl.GetBufferParameteri64v(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &size);
  else {
    GLint small = 0;
    gl.GetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &small);
    size = small;
  }
  if (supports(gl, 4, 4, "GL_ARB_buffer_storage")) {
    GLint immutable = 0, flags = 0;
    gl.GetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_IMMUTABLE_STORAGE,
                            &immutable);
    gl.GetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_STORAGE_FLAGS, &flags);
    r.copy_only = immutable && !(flags & GL_DYNAMIC_STORAGE_BIT);
    if (r.copy_only && !(gl.GenBuffers && gl.DeleteBuffers && gl.BufferData &&
                         gl.CopyBufferSubData))
      return CUDA_ERROR_NOT_SUPPORTED;
  }
  if (!scope.ok() || size < 0 || size > PTRDIFF_MAX)
    return CUDA_ERROR_INVALID_VALUE;
  if (!size)
    return CUDA_ERROR_OUT_OF_MEMORY;
  r.size = size;
  return cuMemAlloc(&r.device, r.size);
}

CUresult validate_resources(unsigned int count, CUgraphicsResource *resources,
                            bool mapped, std::vector<staged_resource *> &out) {
  if (count != 0 && resources == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  for (unsigned int i = 0; i < count; ++i) {
    staged_resource *staged = find_staged(resources[i]);
    if (!staged || staged->transferring ||
        std::find(out.begin(), out.end(), staged) != out.end())
      return CUDA_ERROR_INVALID_HANDLE;
    if (staged->mapped != mapped)
      return mapped ? CUDA_ERROR_NOT_MAPPED : CUDA_ERROR_ALREADY_MAPPED;
    out.push_back(staged);
  }
  return CUDA_SUCCESS;
}

constexpr unsigned int kRegisterFlags =
    CU_GRAPHICS_REGISTER_FLAGS_READ_ONLY |
    CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD |
    CU_GRAPHICS_REGISTER_FLAGS_SURFACE_LDST |
    CU_GRAPHICS_REGISTER_FLAGS_TEXTURE_GATHER;
constexpr unsigned int kMapFlags = CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY |
                                   CU_GRAPHICS_MAP_RESOURCE_FLAGS_WRITE_DISCARD;

CUresult allocate_image(const gl_api &gl, staged_resource &r,
                        unsigned int flags) {
  const auto target = r.target;
  if (target == GL_RENDERBUFFER)
    return CUDA_ERROR_NOT_SUPPORTED;
  if (!texture_binding(target))
    return CUDA_ERROR_INVALID_VALUE;
  if (!gl.IsTexture(r.name))
    return CUDA_ERROR_INVALID_HANDLE;

  const bool volume = target == GL_TEXTURE_3D;
  {
    gl_scope scope(gl, target, r.name);
    auto query = [&](GLint level, GLenum key) {
      GLint value = 0;
      gl.GetTexLevelParameteriv(layer_target(r, 0), level, key, &value);
      return value;
    };
    auto internal = query(0, GL_TEXTURE_INTERNAL_FORMAT);
    int width = query(0, GL_TEXTURE_WIDTH);
    int height = query(0, GL_TEXTURE_HEIGHT);
    int depth = query(0, GL_TEXTURE_DEPTH);
    if (!scope.ok() || width <= 0 || height <= 0 || depth <= 0)
      return CUDA_ERROR_INVALID_VALUE;
    for (const auto &format : kFormats)
      if (format.internal_format == static_cast<GLenum>(internal))
        r.format = &format;
    if (!r.format)
      return CUDA_ERROR_NOT_SUPPORTED;

    // CUDA exposes the full mip chain. Only transfer levels GL defines.
    for (unsigned int level = 0;; ++level) {
      ++r.mip_levels;
      bool defined =
          level == 0 || (query(level, GL_TEXTURE_WIDTH) == width &&
                         query(level, GL_TEXTURE_HEIGHT) == height &&
                         (!(volume || target == GL_TEXTURE_2D_ARRAY) ||
                          query(level, GL_TEXTURE_DEPTH) == depth));
      if (defined) {
        size_t slices = target == GL_TEXTURE_CUBE_MAP ? 6 : depth;
        if (SIZE_MAX / width / height < r.format->pixel_bytes)
          return CUDA_ERROR_OUT_OF_MEMORY;
        size_t stride = size_t(width) * height * r.format->pixel_bytes;
        if ((SIZE_MAX - r.size) / slices < stride)
          return CUDA_ERROR_OUT_OF_MEMORY;
        r.levels.push_back(
            {level, size_t(width), size_t(height), slices, r.size, stride});
        r.size += stride * slices;
      }
      if (target == GL_TEXTURE_RECTANGLE ||
          (width == 1 && height == 1 && (!volume || depth == 1)))
        break;
      width = std::max(1, width / 2);
      height = std::max(1, height / 2);
      if (volume)
        depth = std::max(1, depth / 2);
    }
    if (!scope.ok())
      return CUDA_ERROR_INVALID_VALUE;
  }
  const level_extent &base = r.levels[0];
  CUDA_ARRAY3D_DESCRIPTOR descriptor = {};
  descriptor.Width = base.width;
  descriptor.Height = base.height;
  descriptor.Depth = volume ? base.slices : 0;
  descriptor.Format = r.format->array_format;
  descriptor.NumChannels = r.format->channels;
  if (flags & CU_GRAPHICS_REGISTER_FLAGS_SURFACE_LDST)
    descriptor.Flags |= CUDA_ARRAY3D_SURFACE_LDST;
  if (flags & CU_GRAPHICS_REGISTER_FLAGS_TEXTURE_GATHER)
    descriptor.Flags |= CUDA_ARRAY3D_TEXTURE_GATHER;
  size_t layers = volume ? 1 : base.slices;
  for (size_t layer = 0; layer < layers; ++layer) {
    CUmipmappedArray array = nullptr;
    CUresult result = cuMipmappedArrayCreate(&array, &descriptor, r.mip_levels);
    if (result != CUDA_SUCCESS) {
      release_storage(r);
      return result;
    }
    r.layers.push_back(array);
  }
  return CUDA_SUCCESS;
}
template <typename F>
CUresult with_mapped(CUgraphicsResource resource, F query) {
  std::lock_guard<std::mutex> lock(staged_mutex);
  auto *r = find_staged(resource);
  if (!r)
    return CUDA_ERROR_INVALID_HANDLE;
  if (!r->mapped || r->transferring)
    return CUDA_ERROR_NOT_MAPPED;
  return query(*r);
}
} // namespace

CUresult MappedArray(CUgraphicsResource resource, CUarray *array,
                     unsigned int layer, unsigned int level) {
  if (!array)
    return CUDA_ERROR_INVALID_VALUE;
  return with_mapped(resource, [&](const staged_resource &r) {
    if (!r.format)
      return CUDA_ERROR_NOT_MAPPED_AS_ARRAY;
    if (layer >= r.layers.size() || level >= r.mip_levels)
      return CUDA_ERROR_INVALID_VALUE;
    return cuMipmappedArrayGetLevel(array, r.layers[layer], level);
  });
}

CUresult MappedMipmappedArray(CUgraphicsResource resource,
                              CUmipmappedArray *array) {
  if (!array)
    return CUDA_ERROR_INVALID_VALUE;
  return with_mapped(resource, [&](const staged_resource &r) {
    if (!r.format)
      return CUDA_ERROR_NOT_MAPPED_AS_ARRAY;
    if (r.target == GL_TEXTURE_CUBE_MAP || r.target == GL_TEXTURE_2D_ARRAY)
      return CUDA_ERROR_NOT_SUPPORTED;
    *array = r.layers.front();
    return CUDA_SUCCESS;
  });
}

CUresult MappedPointer(CUgraphicsResource resource, CUdeviceptr *ptr,
                       size_t *size) {
  return with_mapped(resource, [&](const staged_resource &r) {
    if (r.format)
      return CUDA_ERROR_NOT_MAPPED_AS_POINTER;
    if (ptr)
      *ptr = r.device;
    if (size)
      *size = r.size;
    return CUDA_SUCCESS;
  });
}

CUresult SetMapFlags(CUgraphicsResource resource, unsigned int flags) {
  std::lock_guard<std::mutex> lock(staged_mutex);
  auto *r = find_staged(resource);
  if (!r)
    return CUDA_ERROR_INVALID_HANDLE;
  if (flags > CU_GRAPHICS_MAP_RESOURCE_FLAGS_WRITE_DISCARD)
    return CUDA_ERROR_INVALID_VALUE;
  if (r->mapped || r->transferring)
    return CUDA_ERROR_ALREADY_MAPPED;
  r->map_flags = flags;
  return CUDA_SUCCESS;
}

CUresult GetDevices(unsigned int *pCudaDeviceCount, CUdevice *pCudaDevices,
                    unsigned int cudaDeviceCount, unsigned int deviceList) {
  // cudaGL.h's CUGLDeviceList uses 1, 2 and 3 for all, current and next.
  if (deviceList < 1 || deviceList > 3)
    return CUDA_ERROR_INVALID_VALUE;
  if (!current_gl())
    return CUDA_ERROR_INVALID_GRAPHICS_CONTEXT;
  // Staging serves any device, so every device can share the GL context.
  int count = 0;
  CUresult result = cuDeviceGetCount(&count);
  if (result != CUDA_SUCCESS)
    return result;
  if (pCudaDeviceCount != nullptr)
    *pCudaDeviceCount = static_cast<unsigned int>(count);
  for (unsigned int i = 0; pCudaDevices != nullptr && i < cudaDeviceCount &&
                           i < static_cast<unsigned int>(count);
       ++i) {
    result = cuDeviceGet(&pCudaDevices[i], static_cast<int>(i));
    if (result != CUDA_SUCCESS)
      return result;
  }
  return CUDA_SUCCESS;
}

CUresult Register(CUgraphicsResource *out, unsigned int name,
                  std::optional<unsigned int> target, unsigned int flags) {
  if (!out || (flags & ~kRegisterFlags) || (flags & kMapFlags) == kMapFlags)
    return CUDA_ERROR_INVALID_VALUE;
  auto *gl = current_gl();
  if (!gl)
    return CUDA_ERROR_INVALID_GRAPHICS_CONTEXT;
  CUcontext context = nullptr;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return result;
  if (!context)
    return CUDA_ERROR_INVALID_CONTEXT;
  auto r = std::make_unique<staged_resource>();
  r->name = name;
  r->target = target.value_or(GL_ARRAY_BUFFER);
  r->map_flags = flags & kMapFlags;
  result = target ? allocate_image(*gl, *r, flags) : allocate_buffer(*gl, *r);
  if (result != CUDA_SUCCESS)
    return result;
  std::lock_guard<std::mutex> lock(staged_mutex);
  *out = reinterpret_cast<CUgraphicsResource>(r.get());
  staged_resources().emplace(*out, std::move(r));
  return CUDA_SUCCESS;
}

CUresult UnregisterResource(CUgraphicsResource resource) {
  std::unique_lock<std::mutex> lock(staged_mutex);
  auto &resources = staged_resources();
  auto it = resources.find(resource);
  if (it == resources.end())
    return CUDA_ERROR_INVALID_HANDLE;
  if (it->second->mapped || it->second->transferring)
    return CUDA_ERROR_ALREADY_MAPPED;
  auto staged = std::move(it->second);
  resources.erase(it);
  lock.unlock();
  release_storage(*staged);
  return CUDA_SUCCESS;
}

CUresult TransferResources(unsigned int count, CUgraphicsResource *resources,
                           CUstream stream, bool map) {
  std::unique_lock<std::mutex> lock(staged_mutex);
  std::vector<staged_resource *> staged;
  CUresult result = validate_resources(count, resources, !map, staged);
  if (result != CUDA_SUCCESS)
    return result;
  const gl_api *gl = current_gl();
  if (!gl)
    return CUDA_ERROR_INVALID_GRAPHICS_CONTEXT;

  const auto skip = map ? CU_GRAPHICS_MAP_RESOURCE_FLAGS_WRITE_DISCARD
                        : CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY;
  std::vector<std::unique_ptr<unsigned char[]>> hosts(count);
  // Reserve the batch before dropping the registry lock. Stream callbacks
  // can use unrelated resources while we wait for these copies.
  for (auto *r : staged)
    r->transferring = true;
  lock.unlock();
  if (map && count && gl->MemoryBarrier &&
      supports(*gl, 4, 2, "GL_ARB_shader_image_load_store"))
    gl->MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT |
                      GL_TEXTURE_UPDATE_BARRIER_BIT);
  for (size_t i = 0; i < count && result == CUDA_SUCCESS; ++i) {
    if (staged[i]->map_flags & skip)
      continue;
    hosts[i].reset(new (std::nothrow) unsigned char[staged[i]->size]);
    if (!hosts[i]) {
      result = CUDA_ERROR_OUT_OF_MEMORY;
      break;
    }
    if (map)
      result = transfer_gl(*gl, *staged[i], hosts[i].get(), true);
    if (result == CUDA_SUCCESS)
      result = transfer_cuda(*staged[i], hosts[i].get(), stream, map);
  }
  // Even on error, queued copies must finish before host storage is freed.
  CUresult synchronized = cuStreamSynchronize(stream);
  if (result == CUDA_SUCCESS)
    result = synchronized;
  if (!map) {
    for (size_t i = 0; i < count && result == CUDA_SUCCESS; ++i)
      if (hosts[i])
        result = transfer_gl(*gl, *staged[i], hosts[i].get(), false);
  }
  lock.lock();
  for (auto *r : staged) {
    r->transferring = false;
    if (result == CUDA_SUCCESS)
      r->mapped = map;
  }
  return result;
}
} // namespace graphics
