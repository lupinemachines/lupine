#include "cuda_client_graphics.h"
#include "gl_context.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace graphics {
namespace {
std::mutex staged_mutex;

struct level_extent {
  size_t width;
  size_t height;
  // Slices in one GL transfer: the depth of a 3D texture, the layers of an
  // array texture, the six faces of a cube map, and 1 otherwise.
  size_t slices;
  // Whether GL has storage at this level. The driver maps the whole mip
  // chain, but only levels GL defines have contents to move.
  bool defined;
};

struct staged_resource : mapping {
  GLuint name;
  GLenum target;
  const texture_format *format = nullptr;
  std::vector<level_extent> levels;

  size_t slice_bytes(const level_extent &level) const {
    return level.width * level.height * format->pixel_bytes;
  }
};

std::unordered_map<CUgraphicsResource, std::unique_ptr<staged_resource>>
    staged_resources;

staged_resource *find_staged(CUgraphicsResource resource) {
  auto it = staged_resources.find(resource);
  return it != staged_resources.end() ? it->second.get() : nullptr;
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

// The copy between one array level and its slice of a host level image.
CUDA_MEMCPY3D array_copy(const staged_resource &staged,
                         const level_extent &level, size_t layer, CUarray array,
                         unsigned char *host, bool to_array) {
  bool volume = staged.target == GL_TEXTURE_3D;
  size_t row = level.width * staged.format->pixel_bytes;
  CUDA_MEMCPY3D copy = {};
  void *slice = host + (volume ? 0 : layer * staged.slice_bytes(level));
  if (to_array) {
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost = slice;
    copy.srcPitch = row;
    copy.srcHeight = level.height;
    copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.dstArray = array;
  } else {
    copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.srcArray = array;
    copy.dstMemoryType = CU_MEMORYTYPE_HOST;
    copy.dstHost = slice;
    copy.dstPitch = row;
    copy.dstHeight = level.height;
  }
  copy.WidthInBytes = row;
  copy.Height = level.height;
  copy.Depth = volume ? level.slices : 1;
  return copy;
}

// One host buffer per mip level, or a single buffer for a GL buffer object.
using host_storage = std::vector<std::vector<unsigned char>>;

CUresult transfer_gl(const gl_api &gl, const staged_resource &r,
                     host_storage &hosts, bool read) {
  gl_scope scope(gl, r.target, r.name);
  if (!r.format) {
    if (read)
      gl.GetBufferSubData(GL_ARRAY_BUFFER, 0, r.size, hosts.front().data());
    else
      gl.BufferSubData(GL_ARRAY_BUFFER, 0, r.size, hosts.front().data());
    return scope.ok() ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
  }

  const auto format = r.format->transfer_format;
  const auto type = r.format->transfer_type;
  for (size_t level = 0; level < r.levels.size(); ++level) {
    const auto &extent = r.levels[level];
    if (!extent.defined)
      continue;
    // GL transfers array and volume slices together, cube faces separately.
    const size_t faces = r.target == GL_TEXTURE_CUBE_MAP ? 6 : 1;
    for (size_t face = 0; face < faces; ++face) {
      auto target = layer_target(r, face);
      auto *data = hosts[level].data() + face * r.slice_bytes(extent);
      if (read)
        gl.GetTexImage(target, level, format, type, data);
      else if (target == GL_TEXTURE_3D || target == GL_TEXTURE_2D_ARRAY)
        gl.TexSubImage3D(target, level, 0, 0, 0, extent.width, extent.height,
                         extent.slices, format, type, data);
      else
        gl.TexSubImage2D(target, level, 0, 0, extent.width, extent.height,
                         format, type, data);
    }
  }
  return scope.ok() ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
}

CUresult transfer_cuda(const staged_resource &r, host_storage &hosts,
                       CUstream stream, bool upload) {
  if (!r.format) {
    auto *data = hosts.front().data();
    return upload ? cuMemcpyHtoDAsync(r.device, data, r.size, stream)
                  : cuMemcpyDtoHAsync(data, r.device, r.size, stream);
  }
  for (size_t level = 0; level < r.levels.size(); ++level) {
    const auto &extent = r.levels[level];
    if (!extent.defined)
      continue;
    for (size_t layer = 0; layer < r.layers.size(); ++layer) {
      CUarray array = nullptr;
      CUresult result =
          cuMipmappedArrayGetLevel(&array, r.layers[layer], level);
      if (result != CUDA_SUCCESS)
        return result;
      auto copy =
          array_copy(r, extent, layer, array, hosts[level].data(), upload);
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
  GLint size = 0;
  gl.GetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &size);
  if (!scope.ok() || size < 0)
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
    if (staged == nullptr)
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
  r.layered = target == GL_TEXTURE_CUBE_MAP || target == GL_TEXTURE_2D_ARRAY;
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
    for (int level = 0;; ++level) {
      bool defined =
          level == 0 || (query(level, GL_TEXTURE_WIDTH) == width &&
                         query(level, GL_TEXTURE_HEIGHT) == height &&
                         (!(volume || target == GL_TEXTURE_2D_ARRAY) ||
                          query(level, GL_TEXTURE_DEPTH) == depth));
      size_t slices = target == GL_TEXTURE_CUBE_MAP ? 6 : depth;
      r.levels.push_back({size_t(width), size_t(height), slices, defined});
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
  r.mip_levels = r.levels.size();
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
} // namespace

locked_mapping::locked_mapping(CUgraphicsResource resource)
    : lock(staged_mutex), value(find_staged(resource)) {}
bool has_context() { return current_gl() != nullptr; }

CUresult Register(CUgraphicsResource *out, GLuint name,
                  std::optional<GLenum> target, unsigned int flags) {
  if (!out || (flags & ~kRegisterFlags))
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
  staged_resources.emplace(*out, std::move(r));
  return CUDA_SUCCESS;
}

CUresult UnregisterResource(CUgraphicsResource resource) {
  std::lock_guard<std::mutex> lock(staged_mutex);
  staged_resource *staged = find_staged(resource);
  if (staged == nullptr)
    return CUDA_ERROR_INVALID_HANDLE;
  if (staged->mapped)
    return CUDA_ERROR_ALREADY_MAPPED;
  release_storage(*staged);
  staged_resources.erase(resource);
  return CUDA_SUCCESS;
}

CUresult TransferResources(unsigned int count, CUgraphicsResource *resources,
                           CUstream stream, bool map) {
  std::lock_guard<std::mutex> lock(staged_mutex);
  std::vector<staged_resource *> staged;
  CUresult result = validate_resources(count, resources, !map, staged);
  if (result != CUDA_SUCCESS)
    return result;
  const gl_api *gl = current_gl();
  if (!gl)
    return CUDA_ERROR_INVALID_GRAPHICS_CONTEXT;

  const auto skip = map ? CU_GRAPHICS_MAP_RESOURCE_FLAGS_WRITE_DISCARD
                        : CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY;
  std::vector<host_storage> hosts(count);
  for (size_t i = 0; i < count; ++i) {
    const auto &r = *staged[i];
    if (r.map_flags & skip)
      continue;
    if (r.format) {
      for (const auto &level : r.levels)
        hosts[i].emplace_back(
            level.defined ? r.slice_bytes(level) * level.slices : 0);
    } else {
      hosts[i].emplace_back(r.size);
    }
    if (map) {
      result = transfer_gl(*gl, r, hosts[i], true);
      if (result != CUDA_SUCCESS)
        break;
    }
    result = transfer_cuda(r, hosts[i], stream, map);
    if (result != CUDA_SUCCESS)
      break;
  }
  // Even on error, queued copies must finish before host storage is freed.
  CUresult synchronized = cuStreamSynchronize(stream);
  if (result != CUDA_SUCCESS)
    return result;
  if (synchronized != CUDA_SUCCESS)
    return synchronized;
  if (!map) {
    for (size_t i = 0; i < count; ++i) {
      if (hosts[i].empty())
        continue;
      result = transfer_gl(*gl, *staged[i], hosts[i], false);
      if (result != CUDA_SUCCESS)
        return result;
    }
  }
  for (auto *resource : staged)
    resource->mapped = map;
  return CUDA_SUCCESS;
}
} // namespace graphics
