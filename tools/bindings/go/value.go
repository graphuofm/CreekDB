package creekdb

/*
#include <stdlib.h>
#include "creekdb/creekdb_c.h"
*/
import "C"

import (
	"fmt"
	"math/big"
	"sort"
	"time"
	"unsafe"
)

// Decimal is the exact text of a DECIMAL value, such as "-12.50".
type Decimal string

// Interval is an INTERVAL value.
type Interval struct {
	Months int32
	Days   int32
	Micros int64
}

// Period is a PERIOD value: [Start, End) in microseconds; End is math.MaxInt64 when unbounded.
type Period struct {
	Start int64
	End   int64
}

// InternalID is the identity of a node or relationship.
type InternalID struct {
	TableID uint64
	Offset  uint64
}

// MapEntry is one entry of a MAP value.
type MapEntry struct {
	Key   any
	Value any
}

// Union is a UNION value: the name of the active member and its value.
type Union struct {
	Tag   string
	Value any
}

// Date is a DATE value: days since 1970-01-01. A time.Time parameter is a TIMESTAMP.
type Date int32

// Time returns the date at midnight UTC.
func (d Date) Time() time.Time {
	return time.Unix(int64(d)*86400, 0).UTC()
}

// toGo converts a value; v stays owned by the caller, whose goroutine is on a locked thread.
//
// NULL nil; BOOL bool; the integer types int8 .. int64 and uint8 .. uint64; INT128 and UINT128
// *big.Int; FLOAT float32; DOUBLE float64; DECIMAL Decimal; STRING, UUID, JSON string; BLOB []byte;
// DATE Date; timestamps time.Time in UTC; INTERVAL Interval; PERIOD Period; INTERNAL_ID InternalID;
// LIST and ARRAY []any; MAP []MapEntry; STRUCT, NODE, REL, PATH map[string]any; UNION Union.
func toGo(v *C.creekdb_value) (any, error) {
	if bool(C.creekdb_value_is_null(v)) {
		return nil, nil
	}
	switch id := C.creekdb_value_get_type_id(v); id {
	case C.CREEKDB_TYPE_ANY:
		return nil, nil
	case C.CREEKDB_TYPE_BOOL:
		var out C.bool
		if C.creekdb_value_get_bool(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return bool(out), nil
	case C.CREEKDB_TYPE_INT8:
		var out C.int8_t
		if C.creekdb_value_get_int8(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return int8(out), nil
	case C.CREEKDB_TYPE_INT16:
		var out C.int16_t
		if C.creekdb_value_get_int16(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return int16(out), nil
	case C.CREEKDB_TYPE_INT32:
		var out C.int32_t
		if C.creekdb_value_get_int32(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return int32(out), nil
	case C.CREEKDB_TYPE_INT64:
		var out C.int64_t
		if C.creekdb_value_get_int64(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return int64(out), nil
	case C.CREEKDB_TYPE_UINT8:
		var out C.uint8_t
		if C.creekdb_value_get_uint8(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return uint8(out), nil
	case C.CREEKDB_TYPE_UINT16:
		var out C.uint16_t
		if C.creekdb_value_get_uint16(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return uint16(out), nil
	case C.CREEKDB_TYPE_UINT32:
		var out C.uint32_t
		if C.creekdb_value_get_uint32(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return uint32(out), nil
	case C.CREEKDB_TYPE_UINT64:
		var out C.uint64_t
		if C.creekdb_value_get_uint64(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return uint64(out), nil
	case C.CREEKDB_TYPE_INT128:
		var out C.creekdb_int128
		if C.creekdb_value_get_int128(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		text := takeString(C.creekdb_int128_to_string(out))
		i, _ := new(big.Int).SetString(text, 10)
		return i, nil
	case C.CREEKDB_TYPE_UINT128:
		var out C.creekdb_uint128
		if C.creekdb_value_get_uint128(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		text := takeString(C.creekdb_uint128_to_string(out))
		i, _ := new(big.Int).SetString(text, 10)
		return i, nil
	case C.CREEKDB_TYPE_FLOAT:
		var out C.float
		if C.creekdb_value_get_float(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return float32(out), nil
	case C.CREEKDB_TYPE_DOUBLE:
		var out C.double
		if C.creekdb_value_get_double(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return float64(out), nil
	case C.CREEKDB_TYPE_DECIMAL:
		var out *C.char
		if C.creekdb_value_get_decimal_string(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return Decimal(takeString(out)), nil
	case C.CREEKDB_TYPE_STRING, C.CREEKDB_TYPE_UUID, C.CREEKDB_TYPE_JSON:
		var out *C.char
		if C.creekdb_value_get_string(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return takeString(out), nil
	case C.CREEKDB_TYPE_BLOB:
		var data *C.uint8_t
		var size C.uint64_t
		if C.creekdb_value_get_blob(v, &data, &size) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		defer C.creekdb_free(unsafe.Pointer(data))
		return C.GoBytes(unsafe.Pointer(data), C.int(size)), nil
	case C.CREEKDB_TYPE_DATE:
		var out C.int32_t
		if C.creekdb_value_get_date(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return Date(out), nil
	case C.CREEKDB_TYPE_TIMESTAMP, C.CREEKDB_TYPE_TIMESTAMP_TZ:
		var out C.int64_t
		if C.creekdb_value_get_timestamp(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return time.UnixMicro(int64(out)).UTC(), nil
	case C.CREEKDB_TYPE_TIMESTAMP_SEC:
		var out C.int64_t
		if C.creekdb_value_get_timestamp_sec(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return time.Unix(int64(out), 0).UTC(), nil
	case C.CREEKDB_TYPE_TIMESTAMP_MS:
		var out C.int64_t
		if C.creekdb_value_get_timestamp_ms(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return time.UnixMilli(int64(out)).UTC(), nil
	case C.CREEKDB_TYPE_TIMESTAMP_NS:
		var out C.int64_t
		if C.creekdb_value_get_timestamp_ns(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return time.Unix(0, int64(out)).UTC(), nil
	case C.CREEKDB_TYPE_INTERVAL:
		var out C.creekdb_interval
		if C.creekdb_value_get_interval(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return Interval{int32(out.months), int32(out.days), int64(out.micros)}, nil
	case C.CREEKDB_TYPE_PERIOD:
		var start, end C.int64_t
		if C.creekdb_value_get_period(v, &start, &end) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return Period{int64(start), int64(end)}, nil
	case C.CREEKDB_TYPE_INTERNAL_ID:
		var out C.creekdb_internal_id
		if C.creekdb_value_get_internal_id(v, &out) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		return InternalID{uint64(out.table_id), uint64(out.offset)}, nil
	case C.CREEKDB_TYPE_LIST, C.CREEKDB_TYPE_ARRAY:
		return childrenToGo(v)
	case C.CREEKDB_TYPE_MAP:
		children, err := childrenToGo(v)
		if err != nil {
			return nil, err
		}
		entries := make([]MapEntry, len(children))
		for i, child := range children {
			entry := child.(map[string]any)
			entries[i] = MapEntry{entry["key"], entry["value"]}
		}
		return entries, nil
	case C.CREEKDB_TYPE_STRUCT, C.CREEKDB_TYPE_NODE, C.CREEKDB_TYPE_REL, C.CREEKDB_TYPE_PATH:
		count := uint64(C.creekdb_value_get_child_count(v))
		fields := make(map[string]any, count)
		for i := uint64(0); i < count; i++ {
			var name *C.char
			if C.creekdb_value_get_field_name(v, C.uint64_t(i), &name) != C.CREEKDB_SUCCESS {
				return nil, lastError()
			}
			key := takeString(name)
			field, err := childToGo(v, i)
			if err != nil {
				return nil, err
			}
			fields[key] = field
		}
		return fields, nil
	case C.CREEKDB_TYPE_UNION:
		var name *C.char
		if C.creekdb_value_get_union_member_name(v, &name) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		tag := takeString(name)
		var member *C.creekdb_value
		if C.creekdb_value_get_union_value(v, &member) != C.CREEKDB_SUCCESS {
			return nil, lastError()
		}
		defer C.creekdb_value_destroy(member)
		value, err := toGo(member)
		if err != nil {
			return nil, err
		}
		return Union{tag, value}, nil
	default:
		return nil, &Error{fmt.Sprintf("unknown value type %d", int(id))}
	}
}

func childToGo(v *C.creekdb_value, index uint64) (any, error) {
	var child *C.creekdb_value
	if C.creekdb_value_get_child(v, C.uint64_t(index), &child) != C.CREEKDB_SUCCESS {
		return nil, lastError()
	}
	defer C.creekdb_value_destroy(child)
	return toGo(child)
}

func childrenToGo(v *C.creekdb_value) ([]any, error) {
	count := uint64(C.creekdb_value_get_child_count(v))
	out := make([]any, count)
	for i := uint64(0); i < count; i++ {
		child, err := childToGo(v, i)
		if err != nil {
			return nil, err
		}
		out[i] = child
	}
	return out, nil
}

func checkedValue(v *C.creekdb_value) (*C.creekdb_value, error) {
	if v == nil {
		return nil, lastError()
	}
	return v, nil
}

var (
	twoTo64     = new(big.Int).Lsh(big.NewInt(1), 64)
	twoTo128    = new(big.Int).Lsh(big.NewInt(1), 128)
	minInt128   = new(big.Int).Neg(new(big.Int).Lsh(big.NewInt(1), 127))
	limitInt128 = new(big.Int).Lsh(big.NewInt(1), 127)
)

// bigToValue picks the narrowest type: INT64, UINT64, INT128, UINT128.
func bigToValue(i *big.Int) (*C.creekdb_value, error) {
	if i.IsInt64() {
		return checkedValue(C.creekdb_value_create_int64(C.int64_t(i.Int64())))
	}
	if i.IsUint64() {
		return checkedValue(C.creekdb_value_create_uint64(C.uint64_t(i.Uint64())))
	}
	if i.Cmp(minInt128) < 0 || i.Cmp(twoTo128) >= 0 {
		return nil, &Error{i.String() + " does not fit in 128 bits"}
	}
	// Two's complement in 128 bits.
	bits := new(big.Int).Set(i)
	if bits.Sign() < 0 {
		bits.Add(bits, twoTo128)
	}
	low := new(big.Int).Mod(bits, twoTo64).Uint64()
	high := new(big.Int).Rsh(bits, 64).Uint64()
	if i.Cmp(limitInt128) >= 0 {
		return checkedValue(C.creekdb_value_create_uint128(C.creekdb_uint128{low: C.uint64_t(low), high: C.uint64_t(high)}))
	}
	return checkedValue(C.creekdb_value_create_int128(C.creekdb_int128{low: C.uint64_t(low), high: C.int64_t(int64(high))}))
}

// fromGo makes a value for a parameter; the caller destroys it, on a locked thread.
//
// nil, bool, all sized integers, int and uint (as INT64 and UINT64), *big.Int, float32, float64,
// string, Decimal (as text), []byte, Date, time.Time (TIMESTAMP, or TIMESTAMP_NS if it has finer
// digits than microseconds), Interval, []any and other slices of these (LIST), and map[string]any
// (STRUCT, fields in name order).
func fromGo(value any) (*C.creekdb_value, error) {
	switch v := value.(type) {
	case nil:
		return checkedValue(C.creekdb_value_create_null())
	case bool:
		return checkedValue(C.creekdb_value_create_bool(C.bool(v)))
	case int8:
		return checkedValue(C.creekdb_value_create_int8(C.int8_t(v)))
	case int16:
		return checkedValue(C.creekdb_value_create_int16(C.int16_t(v)))
	case int32:
		return checkedValue(C.creekdb_value_create_int32(C.int32_t(v)))
	case int64:
		return checkedValue(C.creekdb_value_create_int64(C.int64_t(v)))
	case int:
		return checkedValue(C.creekdb_value_create_int64(C.int64_t(v)))
	case uint8:
		return checkedValue(C.creekdb_value_create_uint8(C.uint8_t(v)))
	case uint16:
		return checkedValue(C.creekdb_value_create_uint16(C.uint16_t(v)))
	case uint32:
		return checkedValue(C.creekdb_value_create_uint32(C.uint32_t(v)))
	case uint64:
		return checkedValue(C.creekdb_value_create_uint64(C.uint64_t(v)))
	case uint:
		return checkedValue(C.creekdb_value_create_uint64(C.uint64_t(v)))
	case *big.Int:
		return bigToValue(v)
	case float32:
		return checkedValue(C.creekdb_value_create_float(C.float(v)))
	case float64:
		return checkedValue(C.creekdb_value_create_double(C.double(v)))
	case string:
		return stringToValue(v)
	case Decimal:
		return stringToValue(string(v))
	case []byte:
		// C.CBytes because the library reads through a pointer and cgo checks Go memory rules.
		if len(v) == 0 {
			return checkedValue(C.creekdb_value_create_blob(nil, 0))
		}
		data := C.CBytes(v)
		defer C.free(data)
		return checkedValue(C.creekdb_value_create_blob((*C.uint8_t)(data), C.uint64_t(len(v))))
	case Date:
		return checkedValue(C.creekdb_value_create_date(C.int32_t(v)))
	case time.Time:
		if v.Nanosecond()%1000 != 0 {
			return checkedValue(C.creekdb_value_create_timestamp_ns(C.int64_t(v.UnixNano())))
		}
		return checkedValue(C.creekdb_value_create_timestamp(C.int64_t(v.UnixMicro())))
	case Interval:
		return checkedValue(C.creekdb_value_create_interval(C.creekdb_interval{
			months: C.int32_t(v.Months), days: C.int32_t(v.Days), micros: C.int64_t(v.Micros)}))
	case []any:
		return listToValue(v)
	case []string:
		return listToValue(toAnySlice(v))
	case []int64:
		return listToValue(toAnySlice(v))
	case []int:
		return listToValue(toAnySlice(v))
	case []float64:
		return listToValue(toAnySlice(v))
	case map[string]any:
		return structToValue(v)
	}
	return nil, &Error{fmt.Sprintf("a %T cannot be a parameter", value)}
}

func stringToValue(text string) (*C.creekdb_value, error) {
	s, err := cString(text)
	if err != nil {
		return nil, err
	}
	defer C.free(unsafe.Pointer(s))
	return checkedValue(C.creekdb_value_create_string(s))
}

func toAnySlice[T any](in []T) []any {
	out := make([]any, len(in))
	for i, v := range in {
		out[i] = v
	}
	return out
}

// pointerArray allocates a C array of n pointers, so that C memory holds the C pointers.
func pointerArray(n int) (unsafe.Pointer, []unsafe.Pointer) {
	if n == 0 {
		return nil, nil
	}
	memory := C.calloc(C.size_t(n), C.size_t(unsafe.Sizeof(uintptr(0))))
	return memory, unsafe.Slice((*unsafe.Pointer)(memory), n)
}

func listToValue(in []any) (*C.creekdb_value, error) {
	memory, elements := pointerArray(len(in))
	defer C.free(memory)
	for i, element := range in {
		v, err := fromGo(element)
		if err != nil {
			destroyAll(elements)
			return nil, err
		}
		elements[i] = unsafe.Pointer(v)
	}
	defer destroyAll(elements)
	return checkedValue(C.creekdb_value_create_list((**C.creekdb_value)(memory), C.uint64_t(len(in))))
}

func structToValue(in map[string]any) (*C.creekdb_value, error) {
	names := make([]string, 0, len(in))
	for name := range in {
		names = append(names, name)
	}
	sort.Strings(names)
	nameMemory, namePointers := pointerArray(len(in))
	defer C.free(nameMemory)
	fieldMemory, fields := pointerArray(len(in))
	defer C.free(fieldMemory)
	defer func() {
		for _, name := range namePointers {
			C.free(name)
		}
		destroyAll(fields)
	}()
	for i, name := range names {
		text, err := cString(name)
		if err != nil {
			return nil, err
		}
		namePointers[i] = unsafe.Pointer(text)
		v, err := fromGo(in[name])
		if err != nil {
			return nil, err
		}
		fields[i] = unsafe.Pointer(v)
	}
	return checkedValue(C.creekdb_value_create_struct((**C.char)(nameMemory), (**C.creekdb_value)(fieldMemory), C.uint64_t(len(in))))
}

func destroyAll(values []unsafe.Pointer) {
	for _, v := range values {
		C.creekdb_value_destroy((*C.creekdb_value)(v))
	}
}
