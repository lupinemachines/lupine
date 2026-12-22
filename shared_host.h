#ifndef LUPINE_SHARED_HOST_H
#define LUPINE_SHARED_HOST_H

#include <cstddef>
#include <cstdint>
#include <string>

// Page-locked memory a client and server on one host map from the same memfd,
// fetched over a local Unix socket.

// Server: the socket's name, or empty when memory is not shared.
std::string lupine_shared_host_listen(const std::string &bulk_token);
// Embedded server: takes ownership of a supervisor-provided listener.
std::string lupine_shared_host_adopt(int listener, const std::string &token);
// Server: a client on this host holds the channel.
bool lupine_shared_host_active();
// Server: a memfd of `bytes` to back an allocation, or -1.
int lupine_shared_host_create(size_t bytes);
// Server: offers the client `fd`, which backs the allocation, and owns it.
void lupine_shared_host_publish(uintptr_t address, size_t bytes, int fd);
// Server: withdraws and closes what was published for `address`, if anything.
void lupine_shared_host_forget(uintptr_t address);
// Server: takes the memfd a client offered to back its next allocation at
// `address`; -1 when it offered none, -2 when the memfd is too small.
int lupine_shared_host_take_offer(uintptr_t address, size_t bytes);

// Client: the channel after proving the session with its token, or -1.
// Embedded sessions accept only a socket basename in the local mount.
int lupine_shared_host_connect(const char *name, const char *token,
                               const char *directory = nullptr);
// Client: the allocation's memfd; -1 when not shared, -2 when the channel
// failed.
int lupine_shared_host_fetch(int channel, uintptr_t address, size_t bytes);
// Client: offers another server's memfd to back an allocation at `address`. 0
// when the server took it, -1 when it did not, -2 when the channel failed.
int lupine_shared_host_offer(int channel, uintptr_t address, size_t bytes,
                             int fd);

#endif
