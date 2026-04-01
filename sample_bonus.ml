const pi: float = 3.14;

struct Point {
  x: int;
  y: int;
}

function inc(a: int): int {
  return a + 1;
}

function main(): int {
  const x = 2 + 3 * 4;
  const f = (n: int) => n + 1;
  const y = x |> inc;
  while y < 20 {
    if y == 18 {
      return f(y);
    } else {
      return add(y, 1);
    }
  }
  return 0;
}

function add(a: int, b: int): int {
  return a + b;
}
