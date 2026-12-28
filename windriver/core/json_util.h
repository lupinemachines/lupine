#ifndef LUPINE_WINDRIVER_JSON_UTIL_H
#define LUPINE_WINDRIVER_JSON_UTIL_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace lupine::windriver {

struct JsonValue {
  enum class Type { Null, Bool, Int, String, Array, Object };

  Type type = Type::Null;
  bool bool_val = false;
  int64_t int_val = 0;
  std::string str_val;
  std::vector<JsonValue> array_val;
  std::map<std::string, JsonValue> object_val;

  static JsonValue make_null();
  static JsonValue make_bool(bool value);
  static JsonValue make_int(int64_t value);
  static JsonValue make_string(std::string value);
  static JsonValue make_array(std::vector<JsonValue> value = {});
  static JsonValue make_object(std::map<std::string, JsonValue> value = {});

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_int() const { return type == Type::Int; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  const JsonValue *find(const std::string &key) const;
  std::string get_string(const std::string &key,
                         const std::string &fallback = "") const;
  bool get_bool(const std::string &key, bool fallback = false) const;
  int64_t get_int(const std::string &key, int64_t fallback = 0) const;
};

bool json_parse(const std::string &text, JsonValue *out,
                std::string *out_error = nullptr);
std::string json_serialize(const JsonValue &value, int indent = 2);

} // namespace lupine::windriver

#endif
