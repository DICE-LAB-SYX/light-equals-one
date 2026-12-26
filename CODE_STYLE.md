# 代码规范

适用于仓库里的全部 Python 代码：场景、人物、特效、合成、工具、测试，没有例外文件。
工具能查的规则写在 `pyproject.toml`，本文只写工具查不到、或者需要说明原因的约定。

| 命令 | 作用 |
|---|---|
| `uv run lint` | ruff 检查，再查本文里 ruff 管不到的几条（`tools/style.py`） |
| `uv run fix` | 自动修复能修的部分 |
| `uvx basedpyright` | 类型检查，`all` 模式 |

三条命令都必须零报错，才算写完。

---

## 1. 两条底线

### 1.1 文件开头没有说明文字

第一行就是 `from __future__ import annotations`，接着是 import。文件做什么，写在 [docs/MODULES.md](docs/MODULES.md)。
只有空的 `__init__.py` 例外。

### 1.2 字段固定的数据必须有类型

一组字段名写死的数据，用 `@dataclass(slots=True)`；没有人改它，就再加 `frozen=True`。不用字典，也不写 `d["字段"]`。

```python
# ❌ 字段名写错一个字母，要等渲到那一帧才知道
keys = [dict(f=770, at=(0.74, -0.16, -0.60), roll=20)]
swing = keys[0].get("rol", 0)

# ✅ 写错当场报错
keys = [Reach(f=770, at=(0.74, -0.16, -0.60), roll=20)]
swing = keys[0].roll
```

字典只用在真正的查找表上：键是数据（帧号、物体名、材质名），值是数字、数组或模型。

```python
cameras: dict[int, Pose]
materials: dict[str, bpy.types.Material]
```

一串选项要往下传时，写成具名参数，或者合成一个选项对象，不用 `**kw` 接住再转手。

---

## 2. 类型

### 2.1 不绕过检查

`basedpyright` 的 `all` 模式必须零报错、零警告。下面这些都不能用：

- `# type: ignore`、`# pyright: …`、`# noqa`
- 在 `pyproject.toml` 里关规则，或者把某个文件排除在外
- 写 `Any`，或者为了不报错把类型放宽成 `object`
- 用 `cast` 盖住对不上的类型

报错说明类型没有写对，就改类型：补上参数，判断 `None`，换成模型。

唯一关掉的规则是 `reportAny`：numpy 取一个元素、做多数运算，返回的本来就是 `Any`。

`cast` 只用在一种地方：第三方库的边界上，运行时确实是这个类型，而库自己没有写清楚。这种边界集中在小函数里，例如
`common/bl.py`。类型参数不加引号，除非这个名字在运行时不存在。

### 2.2 没有类型的库

库自己带类型的，用库的，不写存根去盖住它。没有类型或者类型不全的，在 `common/` 里包一层，用到多少写多少：

| 库 | 类型从哪来 |
|---|---|
| Blender（`bpy`、`mathutils`、`bmesh`） | 开发依赖 `fake-bpy-module`，加上 `common/bl.py` 的取值函数 |
| cv2 | 自带；它不说结果和输入是同一种数组，用 `common/kinds.py` 的 `like`、`f32` 取回 |
| OpenEXR | `common/exr.py`，读写都经过它 |
| moderngl | 自带，缺的几处在 `common/gl.py` |
| Warp | 自带的类型不认识计算函数里的写法（`v[0]`、`a[i, j]`），从 `common/gpu.py` 导入 `wp` |
| skia | 完全没有，从 `common/drawing.py` 导入 `skia` |
| fontTools、rapidocr、skimage | 只有一处用到，在那里写 `Protocol`，用 `common/untyped.py` 载入 |

`common/warp_types.py` 和 `common/skia_types.py` 只给检查器看，运行的永远是库本身。

`bpy`、`mathutils` 只存在于 Blender 里。`tools/blender_modules` 是给检查器和普通 Python 用的占位包，在 Blender 外导入时会
直接说明原因。

### 2.3 写法

- 泛型用新语法：`class Pool[T]:`、`def first[T](items: list[T]) -> T:`、`type Point = tuple[float, float, float]`。
- 数组、向量的常用类型从 `common/kinds.py` 取，不在各处重复定义。
- 没有子类的类加 `@final`，覆盖父类的方法加 `@override`。
- 返回值写类型，不返回也写 `-> None`。

---

## 3. 常量

模块里的常量写全类型，只写 `Final` 不算：

```python
# ❌
FPS = 24
PETALS: Final = 24

# ✅
FPS: Final[int] = 24
PETALS: Final[int] = 24
PEN: Final[tuple[float, float, float]] = (0.02, 0.0, 0.31)
```

- 一行只定义一个常量，不写 `W, H = 1920, 804`。
- 同一个含义的数字只定义一次，其他地方引用它。
- 一组天然在一起的常量，合成一个 dataclass 或枚举。

---

## 4. 导入和分层

- 包之间用完整路径：`from blender.shots import peel`。不改 `sys.path`，不用 `from x import *`。
- 顺序交给 ruff，不手工调。
- 默认写在文件顶部。只有两种情况写进函数里：会造成循环导入；或者模块很重、多数时候用不到。
- `if TYPE_CHECKING:` 只用于上面两种情况，以及同时要在 Blender 外运行的文件里导入 `bpy`。
- 导入不能有“顺便做了什么”的副作用。需要登记、需要初始化，就写成函数，由使用者调用。

```text
common/    路径、输出、类型别名、Blender 取值        谁都可以用，它不依赖别人
char/      人物：建模、动作、表情、布料
blender/   镜头框架 lib/ 和每个镜头 shots/          可以用 char/
fx/        Warp 特效
comp/      合成、调色、字幕
tools/     命令行：准备、渲染、收尾                  可以用上面所有
tests/     对成片的 128 项检验
```

下层不导入 `tools/`，这一条由 ruff 检查。

---

## 5. 写法

### 5.1 命名

函数、方法、参数、变量、属性用 `snake_case`，类用 `PascalCase`，常量用 `UPPER_CASE`。公式里的单字母可以保留，一律小写；
一批同类的数据用复数，例如 `p` 是一个点，`ps` 是一组点。不用 `l`、`O`、`I`。

声明别人库里的函数时（函数体只有 `...`），名字照库里的写。

### 5.2 取到值马上判断，用 `:=`

```python
if (action := data.action) is None:
    return
if curve := action.fcurves.find("location"):
    curve.update()
```

同时出现 `not`、比较或 `and` / `or` 时，赋值要加括号。没有跟着判断的赋值，照常写成一行。

### 5.3 语句就是语句

- 不用列表推导式做循环，不用 `a and f()` 做判断，写成 `for` 和 `if`。
- 函数用 `def`，不把 `lambda` 赋给变量。
- 不要的返回值写 `_ = f()`；解包时不要的部分写 `_name`。
- 输出用 `common.say.say`，不用 `print`。

### 5.4 调用换行就写参数名

一行放得下，按位置传；参数跨了行，每个都写名字。第三方函数按它自己的习惯。

```python
look = camera((0, -4, 1.2), (0, 0, 1.2), 50)

look = camera(
    loc=(0, -4, 1.2),
    look=(0, 0, 1.2),
    lens=50,
)
```

---

## 6. 格式

- 行宽 120，双引号，换行符 LF。
- 顶层的 `def` 和 `class` 之间空**一行**，只有声明（函数体是 `...`）可以紧挨着；文件开头的 import 后面空两行。因此不要运行 `ruff format`，它会改成两行。

---

## 7. 注释

- 写“为什么是这个值，改了会怎样”，不写代码已经说明的事，也不写修改经过。
- docstring 只在签名看不出行为时写，尽量一句话。
- 长注释放在语句上方，不拖在行尾。

---

## 8. 决定画面的代码

`blender/`、`char/`、`fx/`、`comp/` 里，一个数字的写法就可能改变画面：

- 随机数固定种子，动画只由帧号决定，同一帧重渲不应出现看得见的差别。已知的例外写在
  [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)。
- 只为整理代码时，不改浮点运算的次序、数组的精度、取随机数的次序和 Blender 物体的名字。
- Warp 会在运行时读函数的类型，`@wp.func`、`@wp.kernel`、`@wp.struct` 里的注解必须是真实存在的 Warp 类型；
  之后要修改的变量用 `wp.float32(0.0)` 声明，不能写成 `0.0`。
- 缓存按源码的哈希命名。改了源码，相关的缓存会重新计算，这是正常的。
- 改完至少用 `uv run film shot` 渲一帧，和改动前对比。

石柱上刻的代码和片尾滚动的 `S07.py`，是拍摄时的源码，保存在 `blender/shots/cathedral_tex.py` 和 `comp/filmed/`。
它们是画面的一部分，不随代码更新。

---

## 9. 依赖

- 依赖写在 `pyproject.toml`，版本锁在 `uv.lock`，两个文件一起提交。
- 用 `uv add <包>` 添加；只在检查或测试时用的，加 `--group lint` 或 `--group test`。
- Blender 自带的 Python 要用的包放在 `blender` 分组，改完运行 `uv run film setup`。

---

## 10. 提交

一个 emoji 加一句英文，用动词开头，写清楚做了什么，不写句号。一次提交说不完，就拆成几次。

| emoji | 用于 |
|---|---|
| ✨ | 新的镜头、效果、功能 |
| 🎨 | 代码风格、项目规范 |
| 🐛 | 修复 |
| ⚡️ | 提速 |
| ♻️ | 重构，画面不变 |
| 💄 | 合成、调色、字幕等观感调整 |
| 🍱 | 字体、数据等素材 |
| ✅ | 检验 |
| 📝 | 文档 |
| 🔧 | 工具和配置 |

---

## 提交前自查

- [ ] `uv run lint` 和 `uvx basedpyright` 都是零报错，没有任何忽略注释
- [ ] 没有写死字段名的字典，没有 `**kw` 转手
- [ ] 常量都写了 `Final[具体类型]`
- [ ] 没有 `import *`、`sys.path`、靠导入生效的副作用
- [ ] 跨行的调用都写了参数名
- [ ] 改动过画面代码的话，渲过一帧并和之前对比过
