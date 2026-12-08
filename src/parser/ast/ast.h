#pragma once

// The whole AST. Start reading at statement.h (what parse() returns), then clause.h, pattern.h,
// expression.h, temporal.h, type_name.h.
#include "parser/ast/clause.h"
#include "parser/ast/expression.h"
#include "parser/ast/node.h"
#include "parser/ast/pattern.h"
#include "parser/ast/statement.h"
#include "parser/ast/temporal.h"
#include "parser/ast/type_name.h"
