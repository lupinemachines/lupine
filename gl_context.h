#pragma once

// OpenGL dispatch and state for the calling thread's current context.
// No client build or runtime link dependency on OpenGL.
#define LUPINE_CUDA_COMPAT_TYPES_ONLY
#include "cuda_compat.h"
#undef LUPINE_CUDA_COMPAT_TYPES_ONLY
#include <cstddef>
#include <cstring>
#include <iterator>
#ifdef __linux__
#include <dlfcn.h>
#endif

namespace graphics {
using GLbitfield = unsigned int;
using GLint = int;
using GLint64 = long long;
using GLsizei = int;
using GLboolean = unsigned char;
using GLubyte = unsigned char;
using GLintptr = std::ptrdiff_t;
using GLsizeiptr = std::ptrdiff_t;

#ifdef __linux__
inline void *gl_symbol(const char *name) {
  // libglvnd's libOpenGL and libGL both dispatch to whichever context is
  // current, whether EGL or GLX made it current.
  static void *const libraries[] = {
      dlopen("libOpenGL.so.0", RTLD_LAZY | RTLD_LOCAL),
      dlopen("libGL.so.1", RTLD_LAZY | RTLD_LOCAL),
  };
  using get_proc_address = void *(*)(const char *);
  static void *const egl = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_LOCAL);
  static const auto egl_get_proc = reinterpret_cast<get_proc_address>(
      egl != nullptr ? dlsym(egl, "eglGetProcAddress") : nullptr);
  static const auto glx_get_proc = reinterpret_cast<get_proc_address>(
      libraries[1] != nullptr ? dlsym(libraries[1], "glXGetProcAddressARB")
                              : nullptr);
  for (void *library : libraries) {
    if (library == nullptr)
      continue;
    if (void *symbol = dlsym(library, name))
      return symbol;
  }
  for (get_proc_address get_proc : {egl_get_proc, glx_get_proc}) {
    if (get_proc == nullptr)
      continue;
    if (void *symbol = get_proc(name))
      return symbol;
  }
  return nullptr;
}
#else
// Only Linux clients stage OpenGL objects.
inline void *gl_symbol(const char *) { return nullptr; }
#endif

struct texture_format {
  GLenum internal_format;
  CUarray_format array_format;
  unsigned int channels;
  GLenum transfer_format;
  GLenum transfer_type;
  size_t pixel_bytes;
};

#include "codegen/gen_gl.inc"

inline const gl_api *current_gl() {
  static const gl_api gl;
  // glGetString answers null without a current context.
  return gl.available && gl.GetString(GL_VERSION) ? &gl : nullptr;
}

// A loader can return a dispatch stub even if the current context lacks
// the feature. Check the version or extension on this thread.
inline bool supports(const gl_api &gl, int major, int minor,
                     const char *extension = nullptr) {
  auto *v = gl.GetString(GL_VERSION);
  if (!v || v[0] < '3' || v[0] > '9')
    return false;
  if (v[0] > '0' + major || (v[0] == '0' + major && v[2] >= '0' + minor))
    return true;
  if (!extension || !gl.GetStringi)
    return false;
  GLint count = 0;
  gl.GetIntegerv(GL_NUM_EXTENSIONS, &count);
  for (GLint i = 0; i < count; ++i) {
    auto *name = gl.GetStringi(GL_EXTENSIONS, i);
    if (name &&
        std::strcmp(reinterpret_cast<const char *>(name), extension) == 0)
      return true;
  }
  return false;
}

// An immutable buffer without GL_DYNAMIC_STORAGE_BIT permits GPU copies
// but not glBufferSubData. Restore the app's copy binding even on failure.
inline void copy_to_buffer(const gl_api &gl, GLsizeiptr size,
                           const void *data) {
  GLint previous = 0;
  GLuint temp = 0;
  gl.GetIntegerv(GL_COPY_READ_BUFFER_BINDING, &previous);
  gl.GenBuffers(1, &temp);
  gl.BindBuffer(GL_COPY_READ_BUFFER, temp);
  gl.BufferData(GL_COPY_READ_BUFFER, size, data, GL_STREAM_COPY);
  gl.CopyBufferSubData(GL_COPY_READ_BUFFER, GL_ARRAY_BUFFER, 0, 0, size);
  gl.BindBuffer(GL_COPY_READ_BUFFER, previous);
  gl.DeleteBuffers(1, &temp);
}

inline GLenum texture_binding(GLenum target) {
  switch (target) {
  case GL_TEXTURE_2D:
    return GL_TEXTURE_BINDING_2D;
  case GL_TEXTURE_3D:
    return GL_TEXTURE_BINDING_3D;
  case GL_TEXTURE_RECTANGLE:
    return GL_TEXTURE_BINDING_RECTANGLE;
  case GL_TEXTURE_CUBE_MAP:
    return GL_TEXTURE_BINDING_CUBE_MAP;
  case GL_TEXTURE_2D_ARRAY:
    return GL_TEXTURE_BINDING_2D_ARRAY;
  }
  return 0;
}

// GL has no API to put errors back. Clear pending errors before checking
// operations performed by the shim.
class gl_scope {
public:
  gl_scope(const gl_api &gl, GLenum target, GLuint name)
      : gl_(gl), target_(target),
        bind_(target == GL_ARRAY_BUFFER ? gl.BindBuffer : gl.BindTexture) {
    ok();
    gl.GetIntegerv(target == GL_ARRAY_BUFFER ? GL_ARRAY_BUFFER_BINDING
                                             : texture_binding(target),
                   &previous_);
    bind_(target, name);
  }
  ~gl_scope() { bind_(target_, previous_); }
  bool ok() const {
    if (gl_.GetError() == GL_NO_ERROR)
      return true;
    for (int i = 0; i < 32 && gl_.GetError() != GL_NO_ERROR; ++i) {
    }
    return false;
  }

private:
  const gl_api &gl_;
  GLenum target_;
  decltype(gl_api::BindTexture) bind_;
  GLint previous_ = 0;
};

// Only texture transfers need tightly packed host memory. Leave the opposite
// direction's pixel-store state and buffer binding alone.
class pixel_transfer {
  static constexpr GLenum pack[] = {GL_PACK_ALIGNMENT,    GL_PACK_ROW_LENGTH,
                                    GL_PACK_SKIP_ROWS,    GL_PACK_SKIP_PIXELS,
                                    GL_PACK_IMAGE_HEIGHT, GL_PACK_SKIP_IMAGES,
                                    GL_PACK_SWAP_BYTES};
  static constexpr GLenum unpack[] = {
      GL_UNPACK_ALIGNMENT,   GL_UNPACK_ROW_LENGTH,   GL_UNPACK_SKIP_ROWS,
      GL_UNPACK_SKIP_PIXELS, GL_UNPACK_IMAGE_HEIGHT, GL_UNPACK_SKIP_IMAGES,
      GL_UNPACK_SWAP_BYTES};
  const gl_api &gl;
  const GLenum *keys;
  GLenum buffer;
  GLint previous = 0;
  GLint saved[std::size(pack)] = {};

public:
  pixel_transfer(const gl_api &api, bool read)
      : gl(api), keys(read ? pack : unpack),
        buffer(read ? GL_PIXEL_PACK_BUFFER : GL_PIXEL_UNPACK_BUFFER) {
    static_assert(std::size(pack) == std::size(unpack));
    gl.GetIntegerv(read ? GL_PIXEL_PACK_BUFFER_BINDING
                        : GL_PIXEL_UNPACK_BUFFER_BINDING,
                   &previous);
    gl.BindBuffer(buffer, 0);
    for (size_t i = 0; i < std::size(saved); ++i) {
      gl.GetIntegerv(keys[i], &saved[i]);
      gl.PixelStorei(keys[i], i == 0 ? 1 : 0);
    }
  }
  ~pixel_transfer() {
    for (size_t i = 0; i < std::size(saved); ++i)
      gl.PixelStorei(keys[i], saved[i]);
    gl.BindBuffer(buffer, previous);
  }
};
} // namespace graphics
