#ifndef LUPINE_SHARED_HOST_H
#define LUPINE_SHARED_HOST_H

#include <cstddef>
#include <cstdint>
#include <string>

// Page-locked memory a client and server on one host map from the same memfd,
// fetched over an abstract unix socket that only reaches the same host.

// Server: the socket's name, or empty when memory is not shared.
std::string lupine_shared_host_listen(const std::string &bulk_token);
// Server: a client on this host holds the channel.
bool lupine_shared_host_active();
// Server: a memfd of `bytes` to back an allocation, or -1.
int lupine_shared_host_create(size_t bytes);
// Server: offers the client `fd`, which backs the allocation, and owns it.
void lupine_shared_host_publish(uintptr_t address, size_t bytes, int fd);
// Server: withdraws and closes what was published for `address`, if anything.
void lupine_shared_host_forget(uintptr_t address);

// Client: the channel after proving the session with its token, or -1.
int lupine_shared_host_connect(const char *name, const char *bulk_token);
// Client: the allocation's memfd; -1 when not shared, -2 when the channel
// failed.
int lupine_shared_host_fetch(int channel, uintptr_t address, size_t bytes);

#endif
