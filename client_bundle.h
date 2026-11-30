#ifndef LUPINE_CLIENT_BUNDLE_H
#define LUPINE_CLIENT_BUNDLE_H

#include <stddef.h>

#include <string>

struct lupine_client_bundle_chunk {
  const char *data;
  size_t size;
};

struct lupine_client_bundle_payload {
  const char *etag;
  const char *content_digest;
  const lupine_client_bundle_chunk *chunks;
  size_t chunk_count;
  size_t size;
};

struct lupine_client_bundle_entry {
  const char *platform;
  const lupine_client_bundle_payload *payload;
};

struct lupine_client_bundle_registry {
  const lupine_client_bundle_entry *entries;
  size_t entry_count;
};

extern const lupine_client_bundle_registry lupine_embedded_client_bundles;

const lupine_client_bundle_payload *
lupine_client_bundle_lookup(const lupine_client_bundle_registry *registry,
                            const std::string &platform);

bool lupine_client_bundle_request_platform(const std::string &path,
                                           std::string *platform);

// The status that answers a request for a client bundle, over HTTP/1.1 or a
// bootstrap connection: 405 for a method other than GET or HEAD, 404 for a path
// that names no platform, 503 when registry has no bundle for it, 304 when
// if_none_match is the bundle's ETag, and 200. bundle is set for 304 and 200.
int lupine_client_bundle_answer(const std::string &method,
                                const std::string &path,
                                const std::string &if_none_match,
                                const lupine_client_bundle_registry *registry,
                                const lupine_client_bundle_payload **bundle);

#endif
