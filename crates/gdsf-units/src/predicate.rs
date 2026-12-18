//! Small expression grammar, not a host-language evaluator. A comparison
//! chain retains its middle operands so each is evaluated only once.

use crate::Error;

type Comparison = fn(f64, f64) -> bool;
type Operation = fn(f64, f64) -> f64;

#[derive(Debug)]
pub(super) struct Predicate {
    first: Expr,
    rest: Vec<(Comparison, Expr)>,
}

#[derive(Debug)]
enum Expr {
    Slot(usize),
    Number(f64),
    Negate(Box<Expr>),
    Binary(Box<Expr>, Operation, Box<Expr>),
}

impl Expr {
    fn eval(&self, input: &[f64]) -> Option<f64> {
        let value = match self {
            Self::Slot(index) => *input.get(*index)?,
            Self::Number(n) => *n,
            Self::Negate(expr) => -expr.eval(input)?,
            Self::Binary(left, op, right) => op(left.eval(input)?, right.eval(input)?),
        };
        // In particular, don't let infinity or NaN make `1 / . != 0` pass.
        value.is_finite().then_some(value)
    }
}

impl Predicate {
    pub(super) fn accepts(&self, input: f64) -> bool {
        let input = std::slice::from_ref(&input);
        let Some(mut left) = self.first.eval(input) else {
            return false;
        };
        for (compare, expr) in &self.rest {
            let Some(right) = expr.eval(input) else {
                return false;
            };
            if !compare(left, right) {
                return false;
            }
            left = right;
        }
        true
    }

    pub(super) fn parse(text: &str) -> Result<Self, Error> {
        // Prefer the literal reading, especially for signed bounds like `-1 < .`.
        Self::parse_with_prefix(text, false)
            .or_else(|original| Self::parse_with_prefix(text, true).map_err(|_| original))
    }

    fn parse_with_prefix(text: &str, implicit: bool) -> Result<Self, Error> {
        let mut parser = Parser {
            text,
            rest: text,
            prefix_pending: implicit,
            explicit_input: false,
            names: None,
        };
        // Bound both parser recursion and the depth of the evaluated tree.
        if text.len() > 256 {
            return Err(parser.error("predicate exceeds 256 bytes"));
        }
        let first = parser.sum()?;
        let mut rest = Vec::new();
        while !parser.rest.is_empty() {
            let compare = parser.comparison()?;
            rest.push((compare, parser.sum()?));
        }
        if rest.is_empty() {
            return Err(parser.error("expected a comparison"));
        }
        if implicit && parser.explicit_input {
            return Err(parser.error("cannot mix implicit and explicit inputs"));
        }
        if !implicit && !parser.explicit_input {
            return Err(parser.error("expected the input placeholder '.'"));
        }
        Ok(Self { first, rest })
    }
}

/// Numeric expression with named inputs, compiled to indexed operands.
#[derive(Debug)]
pub struct Expression {
    root: Expr,
    names: Vec<String>,
}

impl std::str::FromStr for Expression {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self, Error> {
        let text = text.trim();
        let mut parser = Parser {
            text,
            rest: text,
            prefix_pending: false,
            explicit_input: false,
            names: Some(Vec::new()),
        };
        if text.len() > 256 {
            return Err(parser.error("expression exceeds 256 bytes"));
        }
        let root = parser.sum()?;
        if !parser.rest.is_empty() {
            return Err(parser.error("unexpected token"));
        }
        Ok(Self {
            root,
            names: parser.names.unwrap(),
        })
    }
}

impl Expression {
    /// Distinct inputs, in first-use order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Values follow `names()`. Wrong arity or nonfinite arithmetic fails.
    pub fn evaluate(&self, values: &[f64]) -> Option<f64> {
        if values.len() != self.names.len() {
            return None;
        }
        self.root.eval(values)
    }
}

struct Parser<'a> {
    text: &'a str,
    rest: &'a str,
    prefix_pending: bool,
    explicit_input: bool,
    names: Option<Vec<String>>,
}

impl Parser<'_> {
    fn error(&self, reason: &'static str) -> Error {
        let offset = self.text.len() - self.rest.len();
        if self.names.is_some() {
            Error::ExpressionSyntax { offset, reason }
        } else {
            Error::Syntax { offset, reason }
        }
    }

    fn take(&mut self, token: &str) -> bool {
        self.rest = self.rest.trim_start();
        if let Some(rest) = self.rest.strip_prefix(token) {
            self.rest = rest;
            true
        } else {
            false
        }
    }

    fn comparison(&mut self) -> Result<Comparison, Error> {
        if self.take("<=") {
            Ok(|a, b| a <= b)
        } else if self.take(">=") {
            Ok(|a, b| a >= b)
        } else if self.take("==") {
            Ok(|a, b| a == b)
        } else if self.take("!=") {
            Ok(|a, b| a != b)
        } else if self.take("<") {
            Ok(|a, b| a < b)
        } else if self.take(">") {
            Ok(|a, b| a > b)
        } else {
            Err(self.error("expected a comparison operator"))
        }
    }

    fn sum(&mut self) -> Result<Expr, Error> {
        let mut left = self.product()?;
        loop {
            let op: Operation = if self.take("+") {
                |a, b| a + b
            } else if self.take("-") {
                |a, b| a - b
            } else {
                return Ok(left);
            };
            left = Expr::Binary(Box::new(left), op, Box::new(self.product()?));
        }
    }

    fn product(&mut self) -> Result<Expr, Error> {
        let mut left = self.atom()?;
        loop {
            let op: Operation = if self.take("*") {
                |a, b| a * b
            } else if self.take("/") {
                |a, b| a / b
            } else if self.take("%") {
                |a, b| a % b
            } else {
                return Ok(left);
            };
            left = Expr::Binary(Box::new(left), op, Box::new(self.atom()?));
        }
    }

    fn atom(&mut self) -> Result<Expr, Error> {
        // Insert a token, not a character: preserve byte offsets and never
        // turn a leading digit into the fractional part of a decimal.
        if std::mem::take(&mut self.prefix_pending) {
            return Ok(Expr::Slot(0));
        }
        if self.take("(") {
            let expr = self.sum()?;
            if !self.take(")") {
                return Err(self.error("expected ')'"));
            }
            return Ok(expr);
        }
        if self.take("-") {
            return Ok(Expr::Negate(Box::new(self.atom()?)));
        }
        if self.take("+") {
            return self.atom();
        }

        if let Some(names) = &mut self.names {
            if self
                .rest
                .starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            {
                let end = self
                    .rest
                    .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .unwrap_or(self.rest.len());
                let (name, rest) = self.rest.split_at(end);
                self.rest = rest;
                let index = names.iter().position(|n| n == name).unwrap_or_else(|| {
                    names.push(name.to_owned());
                    names.len() - 1
                });
                return Ok(Expr::Slot(index));
            }
        }
        // A lone dot is the input; a dot beside digits belongs to a decimal.
        let start = self.rest;
        self.digits();
        if let Some(fraction) = self.rest.strip_prefix('.') {
            self.rest = fraction;
            self.digits();
            if start.len() - self.rest.len() == 1 {
                if self.names.is_some() {
                    return Err(self.error("use a parameter name instead of '.'"));
                }
                self.explicit_input = true;
                return Ok(Expr::Slot(0));
            }
        }
        if start.len() == self.rest.len() {
            return Err(self.error("expected a number, '.' or '('"));
        }
        let mantissa = &start[..start.len() - self.rest.len()];
        if let Some(exponent) = self.rest.strip_prefix(['e', 'E']) {
            self.rest = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
            self.digits();
        }
        let literal = &start[..start.len() - self.rest.len()];
        let number = literal
            .parse::<f64>()
            .map_err(|_| self.error("invalid number"))?;
        if !number.is_finite()
            || (number == 0.0 && mantissa.bytes().any(|b| matches!(b, b'1'..=b'9')))
        {
            return Err(self.error("number out of range"));
        }
        Ok(Expr::Number(number))
    }

    fn digits(&mut self) {
        self.rest = self.rest.trim_start_matches(|ch: char| ch.is_ascii_digit());
    }
}
