#![allow(non_snake_case)]
use std::ffi::{c_char, c_void};
use std::ptr::null_mut;
type Obj = *mut c_void;
extern "C" {
    fn PyObject_GetAttr(o: Obj, k: Obj) -> Obj;
    fn PyObject_CallNoArgs(o: Obj) -> Obj;
    fn PyObject_Call(o: Obj, a: Obj, k: Obj) -> Obj;
    fn PyObject_Vectorcall(o: Obj, a: *const Obj, n: usize, k: Obj) -> Obj;
    fn PyMethod_New(f: Obj, o: Obj) -> Obj;
    fn Py_IncRef(o: Obj);
    fn Py_DecRef(o: Obj);
    fn PyDict_GetItemWithError(d: Obj, k: Obj) -> Obj;
    fn PyDict_Next(d: Obj, i: *mut isize, k: *mut Obj, v: *mut Obj) -> i32;
    fn PyTuple_GetItem(a: Obj, i: isize) -> Obj;
    fn PyTuple_Size(a: Obj) -> isize;
    fn PyList_GetItem(a: Obj, i: isize) -> Obj;
    fn PyList_Size(a: Obj) -> isize;
    fn PyErr_Occurred() -> Obj;
    fn PyUnicode_CompareWithASCIIString(o: Obj, s: *const c_char) -> i32;
}
static mut CTX: Obj = null_mut();
static mut HITS: [u64; 4] = [0; 4];
#[no_mangle]
pub unsafe extern "C" fn init(ctx: Obj) {
    Py_IncRef(ctx);
    CTX = ctx
}
#[no_mangle]
pub unsafe extern "C" fn hits(i: usize) -> u64 {
    HITS[i]
}
unsafe fn ctx(i: isize) -> Obj {
    PyTuple_GetItem(CTX, i)
}
struct Own(Obj);
impl Drop for Own {
    fn drop(&mut self) {
        unsafe {
            if !self.0.is_null() {
                Py_DecRef(self.0)
            }
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn launch(obj: Obj, args: Obj, kw: Obj) -> Obj {
    let current = Own(PyObject_CallNoArgs(ctx(0)));
    if current.0.is_null() {
        return null_mut();
    }
    if current.0 == ctx(1) || PyTuple_Size(args) > 0 {
        let plain = Own(PyObject_GetAttr(obj, ctx(2)));
        if plain.0.is_null() {
            return null_mut();
        }
        HITS[0] += 1;
        return PyObject_Call(plain.0, args, kw);
    }
    HITS[1] += 1;
    let bound = Own(PyMethod_New(ctx(3), obj));
    if bound.0.is_null() {
        return null_mut();
    }
    PyObject_Call(bound.0, args, kw)
}
unsafe fn read_cache(m: Obj, slot: Obj) -> Obj {
    let state = Own(PyObject_GetAttr(m, ctx(5)));
    if state.0.is_null() {
        return null_mut();
    }
    let d = Own(PyObject_GetAttr(m, ctx(6)));
    if d.0.is_null() {
        return null_mut();
    }
    let e = PyDict_GetItemWithError(d.0, slot);
    if e.is_null() || PyTuple_Size(e) != 4 || PyTuple_GetItem(e, 2) != state.0 {
        return null_mut();
    }
    let children = PyTuple_GetItem(e, 0);
    let refs = PyTuple_GetItem(e, 1);
    let n = PyTuple_Size(refs);
    let count = PyList_Size(children);
    if n < 0 || count < 0 {
        return null_mut();
    }
    let mut i = 0;
    for j in -1..count {
        let d = if j < 0 {
            m
        } else {
            PyList_GetItem(children, j)
        };
        let mut pos = 0;
        let mut val = null_mut();
        while PyDict_Next(d, &mut pos, null_mut(), &mut val) != 0 {
            if i >= n || val != PyTuple_GetItem(refs, i) {
                return null_mut();
            }
            i += 1;
        }
    }
    if i != n {
        return null_mut();
    }
    let value = PyTuple_GetItem(e, 3);
    Py_IncRef(value);
    value
}
#[no_mangle]
pub unsafe extern "C" fn cache(_s: Obj, args: *const Obj, n: isize, kw: Obj) -> Obj {
    if n == 3
        && (kw.is_null()
            || (PyTuple_Size(kw) == 1
                && PyUnicode_CompareWithASCIIString(
                    PyTuple_GetItem(kw, 0),
                    b"depth\0".as_ptr().cast(),
                ) == 0))
    {
        let result = read_cache(*args, *args.add(1));
        if !result.is_null() {
            HITS[2] += 1;
            return result;
        }
        if !PyErr_Occurred().is_null() {
            return null_mut();
        }
    }
    HITS[3] += 1;
    PyObject_Vectorcall(ctx(4), args, n as usize, kw)
}
