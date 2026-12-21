#pragma once

// OpenGL dispatch and state for the calling thread's current context.
// No client build or runtime link dependency on OpenGL.
#define LUPINE_CUDA_COMPAT_TYPES_ONLY
#include "cuda_compat.h"
#undef LUPINE_CUDA_COMPAT_TYPES_ONLY
#include <cstddef>
#include <iterator>
#ifdef __linux__
#include <dlfcn.h>
#endif

namespace graphics {
using GLint = int;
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

// Pixel-store state a transfer resets to tight packing, as {pack, unpack}.
constexpr GLenum kPixelStore[][2] = {
    {GL_PACK_ALIGNMENT, GL_UNPACK_ALIGNMENT},
    {GL_PACK_ROW_LENGTH, GL_UNPACK_ROW_LENGTH},
    {GL_PACK_SKIP_ROWS, GL_UNPACK_SKIP_ROWS},
    {GL_PACK_SKIP_PIXELS, GL_UNPACK_SKIP_PIXELS},
    {GL_PACK_IMAGE_HEIGHT, GL_UNPACK_IMAGE_HEIGHT},
    {GL_PACK_SKIP_IMAGES, GL_UNPACK_SKIP_IMAGES},
};

inline const gl_api *current_gl() {
  static const gl_api gl;
  // glGetString answers null without a current context.
  return gl.available && gl.GetString(GL_VERSION) ? &gl : nullptr;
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

// Binds one texture or buffer and resets pixel-store state for tightly packed
// client-memory transfers, restoring the application's state on destruction.
class gl_scope {
public:
  gl_scope(const gl_api &gl, GLenum target, GLuint name)
      : gl_(gl), target_(target),
        bind_(target == GL_ARRAY_BUFFER ? gl.BindBuffer : gl.BindTexture) {
    for (int i = 0; i < 32 && gl_.GetError() != GL_NO_ERROR; ++i) {
    }
    if (target == GL_ARRAY_BUFFER) {
      gl_.GetIntegerv(GL_ARRAY_BUFFER_BINDING, &previous_);
      bind_(target, name);
      return;
    }
    gl_.GetIntegerv(texture_binding(target_), &previous_);
    gl_.GetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &pack_buffer_);
    gl_.GetIntegerv(GL_PIXEL_UNPACK_BUFFER_BINDING, &unpack_buffer_);
    gl_.BindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    gl_.BindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    for (size_t i = 0; i < std::size(kPixelStore); ++i) {
      for (int side = 0; side < 2; ++side) {
        gl_.GetIntegerv(kPixelStore[i][side], &pixel_store_[i][side]);
        gl_.PixelStorei(kPixelStore[i][side], i == 0 ? 1 : 0);
      }
    }
    bind_(target_, name);
  }

  ~gl_scope() {
    bind_(target_, previous_);
    if (target_ == GL_ARRAY_BUFFER)
      return;
    for (size_t i = 0; i < std::size(kPixelStore); ++i) {
      for (int side = 0; side < 2; ++side)
        gl_.PixelStorei(kPixelStore[i][side], pixel_store_[i][side]);
    }
    gl_.BindBuffer(GL_PIXEL_PACK_BUFFER, static_cast<GLuint>(pack_buffer_));
    gl_.BindBuffer(GL_PIXEL_UNPACK_BUFFER, static_cast<GLuint>(unpack_buffer_));
  }

  // Whether every GL call since the scope opened succeeded.
  bool ok() const { return gl_.GetError() == GL_NO_ERROR; }

private:
  const gl_api &gl_;
  GLenum target_;
  decltype(gl_api::BindTexture) bind_;
  GLint previous_ = 0;
  GLint pack_buffer_ = 0;
  GLint unpack_buffer_ = 0;
  GLint pixel_store_[std::size(kPixelStore)][2] = {};
};

} // namespace graphics
