#include "windriver/core/json_util.h"

#include <cctype>
#include <cstdlib>
#include <sstream>

namespace lupine::windriver {

JsonValue JsonValue::make_null() { return JsonValue{}; }

JsonValue JsonValue::make_bool(bool value) {
  JsonValue v;
  v.type = Type::Bool;
  v.bool_val = value;
  return v;
}

JsonValue JsonValue::make_int(int64_t value) {
  JsonValue v;
  v.type = Type::Int;
  v.int_val = value;
  return v;
}

JsonValue JsonValue::make_string(std::string value) {
  JsonValue v;
  v.type = Type::String;
  v.str_val = std::move(value);
  return v;
}

JsonValue JsonValue::make_array(std::vector<JsonValue> value) {
  JsonValue v;
  v.type = Type::Array;
  v.array_val = std::move(value);
  return v;
}

JsonValue JsonValue::make_object(std::map<std::string, JsonValue> value) {
  JsonValue v;
  v.type = Type::Object;
  v.object_val = std::move(value);
  return v;
}

const JsonValue *JsonValue::find(const std::string &key) const {
  if (!is_object()) {
    return nullptr;
  }
  auto it = object_val.find(key);
  return it != object_val.end() ? &it->second : nullptr;
}

std::string JsonValue::get_string(const std::string &key,
                                  const std::string &fallback) const {
  const JsonValue *v = find(key);
  return (v != nullptr && v->is_string()) ? v->str_val : fallback;
}

bool JsonValue::get_bool(const std::string &key, bool fallback) const {
  const JsonValue *v = find(key);
  return (v != nullptr && v->is_bool()) ? v->bool_val : fallback;
}

int64_t JsonValue::get_int(const std::string &key, int64_t fallback) const {
  const JsonValue *v = find(key);
  return (v != nullptr && v->is_int()) ? v->int_val : fallback;
}

namespace {

class Parser {
public:
  explicit Parser(const std::string &text) : text_(text) {}

  bool parse(JsonValue *out, std::string *error) {
    skip_ws();
    if (!parse_value(out, error)) {
      return false;
    }
    skip_ws();
    if (pos_ != text_.size()) {
      set_error(error, "Unexpected trailing characters in JSON");
      return false;
    }
    return true;
  }

private:
  void set_error(std::string *error, const std::string &message) {
    if (error != nullptr) {
      *error = message + " at offset " + std::to_string(pos_);
    }
  }

  void skip_ws() {
    while (pos_ < text_.size() &&
           std::isspace(static_cast<unsigned char>(text_[pos_]))) {
      ++pos_;
    }
  }

  bool consume(char expected) {
    if (pos_ < text_.size() && text_[pos_] == expected) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool parse_value(JsonValue *out, std::string *error) {
    skip_ws();
    if (pos_ >= text_.size()) {
      set_error(error, "Unexpected end of JSON input");
      return false;
    }
    char c = text_[pos_];
    if (c == '{') {
      return parse_object(out, error);
    }
    if (c == '[') {
      return parse_array(out, error);
    }
    if (c == '"') {
      std::string str;
      if (!parse_string(&str, error)) {
        return false;
      }
      *out = JsonValue::make_string(std::move(str));
      return true;
    }
    if (c == 't' && text_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      *out = JsonValue::make_bool(true);
      return true;
    }
    if (c == 'f' && text_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      *out = JsonValue::make_bool(false);
      return true;
    }
    if (c == 'n' && text_.compare(pos_, 4, "null") == 0) {
      pos_ += 4;
      *out = JsonValue::make_null();
      return true;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_int(out, error);
    }
    set_error(error, "Unexpected token in JSON");
    return false;
  }

  bool parse_string(std::string *out, std::string *error) {
    if (!consume('"')) {
      set_error(error, "Expected '\"'");
      return false;
    }
    out->clear();
    while (pos_ < text_.size()) {
      char c = text_[pos_++];
      if (c == '"') {
        return true;
      }
      if (static_cast<unsigned char>(c) < 0x20) {
        set_error(error, "Unescaped control character in JSON string");
        return false;
      }
      if (c == '\\') {
        if (pos_ >= text_.size()) {
          set_error(error, "Unterminated escape in JSON string");
          return false;
        }
        char esc = text_[pos_++];
        switch (esc) {
        case '"':
          out->push_back('"');
          break;
        case '\\':
          out->push_back('\\');
          break;
        case '/':
          out->push_back('/');
          break;
        case 'b':
          out->push_back('\b');
          break;
        case 'f':
          out->push_back('\f');
          break;
        case 'n':
          out->push_back('\n');
          break;
        case 'r':
          out->push_back('\r');
          break;
        case 't':
          out->push_back('\t');
          break;
        case 'u': {
          if (pos_ + 4 > text_.size()) {
            set_error(error, "Short \\u escape in JSON string");
            return false;
          }
          uint32_t cp = 0;
          for (int i = 0; i < 4; ++i) {
            char h = text_[pos_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') {
              cp |= static_cast<uint32_t>(h - '0');
            } else if (h >= 'a' && h <= 'f') {
              cp |= static_cast<uint32_t>(10 + (h - 'a'));
            } else if (h >= 'A' && h <= 'F') {
              cp |= static_cast<uint32_t>(10 + (h - 'A'));
            } else {
              set_error(error, "Invalid hex digit in \\u escape");
              return false;
            }
          }
          if (cp < 0x80) {
            out->push_back(static_cast<char>(cp));
          } else if (cp < 0x800) {
            out->push_back(static_cast<char>(0xc0 | (cp >> 6)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
          } else {
            out->push_back(static_cast<char>(0xe0 | (cp >> 12)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
          }
          break;
        }
        default:
          set_error(error, "Unknown escape in JSON string");
          return false;
        }
      } else {
        out->push_back(c);
      }
    }
    set_error(error, "Unterminated JSON string");
    return false;
  }

  bool parse_int(JsonValue *out, std::string *error) {
    size_t start = pos_;
    if (text_[pos_] == '-') {
      ++pos_;
    }
    if (pos_ >= text_.size() ||
        !std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
      set_error(error, "Invalid JSON number");
      return false;
    }
    while (pos_ < text_.size() &&
           std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
      ++pos_;
    }
    std::string token = text_.substr(start, pos_ - start);
    char *end = nullptr;
    long long parsed = std::strtoll(token.c_str(), &end, 10);
    if (end == nullptr || *end != '\0') {
      set_error(error, "Invalid JSON integer");
      return false;
    }
    *out = JsonValue::make_int(static_cast<int64_t>(parsed));
    return true;
  }

  bool parse_array(JsonValue *out, std::string *error) {
    if (!consume('[')) {
      set_error(error, "Expected '['");
      return false;
    }
    std::vector<JsonValue> items;
    skip_ws();
    if (consume(']')) {
      *out = JsonValue::make_array(std::move(items));
      return true;
    }
    for (;;) {
      JsonValue item;
      if (!parse_value(&item, error)) {
        return false;
      }
      items.push_back(std::move(item));
      skip_ws();
      if (consume(']')) {
        *out = JsonValue::make_array(std::move(items));
        return true;
      }
      if (!consume(',')) {
        set_error(error, "Expected ',' or ']' in JSON array");
        return false;
      }
    }
  }

  bool parse_object(JsonValue *out, std::string *error) {
    if (!consume('{')) {
      set_error(error, "Expected '{'");
      return false;
    }
    std::map<std::string, JsonValue> entries;
    skip_ws();
    if (consume('}')) {
      *out = JsonValue::make_object(std::move(entries));
      return true;
    }
    for (;;) {
      skip_ws();
      std::string key;
      if (!parse_string(&key, error)) {
        return false;
      }
      skip_ws();
      if (!consume(':')) {
        set_error(error, "Expected ':' in JSON object");
        return false;
      }
      JsonValue value;
      if (!parse_value(&value, error)) {
        return false;
      }
      entries[std::move(key)] = std::move(value);
      skip_ws();
      if (consume('}')) {
        *out = JsonValue::make_object(std::move(entries));
        return true;
      }
      if (!consume(',')) {
        set_error(error, "Expected ',' or '}' in JSON object");
        return false;
      }
    }
  }

  const std::string &text_;
  size_t pos_ = 0;
};

void write_escaped(std::ostringstream &out, const std::string &value) {
  out << '"';
  for (unsigned char c : value) {
    switch (c) {
    case '"':
      out << "\\\"";
      break;
    case '\\':
      out << "\\\\";
      break;
    case '\b':
      out << "\\b";
      break;
    case '\f':
      out << "\\f";
      break;
    case '\n':
      out << "\\n";
      break;
    case '\r':
      out << "\\r";
      break;
    case '\t':
      out << "\\t";
      break;
    default:
      if (c < 0x20) {
        static constexpr char kHex[] = "0123456789abcdef";
        out << "\\u00" << kHex[(c >> 4) & 0x0f] << kHex[c & 0x0f];
      } else {
        out << static_cast<char>(c);
      }
      break;
    }
  }
  out << '"';
}

void write_indent(std::ostringstream &out, int depth, int indent) {
  if (indent > 0) {
    for (int i = 0; i < depth * indent; ++i) {
      out << ' ';
    }
  }
}

void serialize_impl(std::ostringstream &out, const JsonValue &value, int depth,
                    int indent) {
  switch (value.type) {
  case JsonValue::Type::Null:
    out << "null";
    break;
  case JsonValue::Type::Bool:
    out << (value.bool_val ? "true" : "false");
    break;
  case JsonValue::Type::Int:
    out << value.int_val;
    break;
  case JsonValue::Type::String:
    write_escaped(out, value.str_val);
    break;
  case JsonValue::Type::Array: {
    if (value.array_val.empty()) {
      out << "[]";
      break;
    }
    out << '[';
    if (indent > 0) {
      out << '\n';
    }
    for (size_t i = 0; i < value.array_val.size(); ++i) {
      write_indent(out, depth + 1, indent);
      serialize_impl(out, value.array_val[i], depth + 1, indent);
      if (i + 1 < value.array_val.size()) {
        out << ',';
      }
      if (indent > 0) {
        out << '\n';
      }
    }
    write_indent(out, depth, indent);
    out << ']';
    break;
  }
  case JsonValue::Type::Object: {
    if (value.object_val.empty()) {
      out << "{}";
      break;
    }
    out << '{';
    if (indent > 0) {
      out << '\n';
    }
    size_t i = 0;
    for (const auto &[k, v] : value.object_val) {
      write_indent(out, depth + 1, indent);
      write_escaped(out, k);
      out << (indent > 0 ? ": " : ":");
      serialize_impl(out, v, depth + 1, indent);
      if (++i < value.object_val.size()) {
        out << ',';
      }
      if (indent > 0) {
        out << '\n';
      }
    }
    write_indent(out, depth, indent);
    out << '}';
    break;
  }
  }
}

} // namespace

bool json_parse(const std::string &text, JsonValue *out,
                std::string *out_error) {
  if (out == nullptr) {
    return false;
  }
  Parser parser(text);
  return parser.parse(out, out_error);
}

std::string json_serialize(const JsonValue &value, int indent) {
  std::ostringstream out;
  serialize_impl(out, value, 0, indent);
  if (indent > 0) {
    out << '\n';
  }
  return out.str();
}

} // namespace lupine::windriver
