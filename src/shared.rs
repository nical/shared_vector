use core::fmt::Debug;
use core::ops::{Deref, DerefMut, Index, IndexMut};
use core::ptr::NonNull;
use core::{mem, ptr};
use core::sync::atomic::Ordering;

use crate::raw;
use crate::alloc::{AllocError, Allocator, Global};
use crate::raw::{BufferSize, HeaderBuffer};
use crate::vector::{Vector, RawVector};
use crate::{grow_amortized, AtomicRefCount, DefaultRefCount, RefCount};

/// A heap allocated, atomically reference counted, immutable contiguous buffer containing elements of type `T`.
///
/// <svg width="280" height="120" viewBox="0 0 74.08 31.75" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="a"><stop offset="0" stop-color="#491c9c"/><stop offset="1" stop-color="#d54b27"/></linearGradient><linearGradient xlink:href="#a" id="b" gradientUnits="userSpaceOnUse" x1="6.27" y1="34.86" x2="87.72" y2="13.24" gradientTransform="translate(-2.64 -18.48)"/></defs><rect width="10.57" height="10.66" x="2.66" y="18.48" ry="1.37" fill="#3dbdaa"/><rect width="10.57" height="10.66" x="15.88" y="18.52" ry="1.37" fill="#3dbdaa"/><rect width="10.57" height="10.66" x="29.11" y="18.52" ry="1.37" fill="#3dbdaa"/><circle cx="33.87" cy="18.56" r=".79" fill="#666"/><circle cx="7.41" cy="18.56" r=".79" fill="#666"/><circle cx="20.64" cy="18.56" r=".79" fill="#666"/><path d="M7.38 18.54c.03-2.63-3.41-2.66-3.41-5.31" fill="none" stroke="#999" stroke-width=".86" stroke-linecap="round"/><path d="M20.64 18.56c0-2.91-15.35-1.36-15.35-5.33" fill="none" stroke="#999" stroke-width=".86" stroke-linecap="round"/><path d="M33.87 18.56c0-3.97-27.26-2.68-27.26-5.33" fill="none" stroke="#999" stroke-width=".86" stroke-linecap="round"/><rect width="68.79" height="10.58" x="2.65" y="2.68" ry="1.37" fill="url(#b)"/><rect width="15.35" height="9.51" x="3.18" y="3.21" ry=".9" fill="#78a2d4"/><rect width="9.26" height="9.51" x="19.85" y="3.2" ry=".9" fill="#eaa577"/><rect width="9.26" height="9.51" x="29.64" y="3.22" ry=".9" fill="#eaa577"/><rect width="9.26" height="9.51" x="39.43" y="3.22" ry=".9" fill="#eaa577"/><rect width="9.26" height="9.51" x="49.22" y="3.21" ry=".9" fill="#eaa577"/><circle cx="62.84" cy="7.97" r=".66" fill="#eaa577"/><circle cx="64.7" cy="7.97" r=".66" fill="#eaa577"/><circle cx="66.55" cy="7.97" r=".66" fill="#eaa577"/></svg>
///
/// See [RefCountedVector].
pub type AtomicSharedVector<T, A = Global> = RefCountedVector<T, AtomicRefCount, A>;

/// A heap allocated, reference counted, immutable contiguous buffer containing elements of type `T`.
///
/// <svg width="280" height="120" viewBox="0 0 74.08 31.75" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="a"><stop offset="0" stop-color="#491c9c"/><stop offset="1" stop-color="#d54b27"/></linearGradient><linearGradient xlink:href="#a" id="b" gradientUnits="userSpaceOnUse" x1="6.27" y1="34.86" x2="87.72" y2="13.24" gradientTransform="translate(-2.64 -18.48)"/></defs><rect width="10.57" height="10.66" x="2.66" y="18.48" ry="1.37" fill="#3dbdaa"/><rect width="10.57" height="10.66" x="15.88" y="18.52" ry="1.37" fill="#3dbdaa"/><rect width="10.57" height="10.66" x="29.11" y="18.52" ry="1.37" fill="#3dbdaa"/><circle cx="33.87" cy="18.56" r=".79" fill="#666"/><circle cx="7.41" cy="18.56" r=".79" fill="#666"/><circle cx="20.64" cy="18.56" r=".79" fill="#666"/><path d="M7.38 18.54c.03-2.63-3.41-2.66-3.41-5.31" fill="none" stroke="#999" stroke-width=".86" stroke-linecap="round"/><path d="M20.64 18.56c0-2.91-15.35-1.36-15.35-5.33" fill="none" stroke="#999" stroke-width=".86" stroke-linecap="round"/><path d="M33.87 18.56c0-3.97-27.26-2.68-27.26-5.33" fill="none" stroke="#999" stroke-width=".86" stroke-linecap="round"/><rect width="68.79" height="10.58" x="2.65" y="2.68" ry="1.37" fill="url(#b)"/><rect width="15.35" height="9.51" x="3.18" y="3.21" ry=".9" fill="#78a2d4"/><rect width="9.26" height="9.51" x="19.85" y="3.2" ry=".9" fill="#eaa577"/><rect width="9.26" height="9.51" x="29.64" y="3.22" ry=".9" fill="#eaa577"/><rect width="9.26" height="9.51" x="39.43" y="3.22" ry=".9" fill="#eaa577"/><rect width="9.26" height="9.51" x="49.22" y="3.21" ry=".9" fill="#eaa577"/><circle cx="62.84" cy="7.97" r=".66" fill="#eaa577"/><circle cx="64.7" cy="7.97" r=".66" fill="#eaa577"/><circle cx="66.55" cy="7.97" r=".66" fill="#eaa577"/></svg>
///
/// See [RefCountedVector].
pub type SharedVector<T, A = Global> = RefCountedVector<T, DefaultRefCount, A>;

/// A heap allocated, reference counted, immutable contiguous buffer containing elements of type `T`.
///
/// <svg width="280" height="120" viewBox="0 0 74.08 31.75" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="a"><stop offset="0" stop-color="#491c9c"/><stop offset="1" stop-color="#d54b27"/></linearGradient><linearGradient xlink:href="#a" id="b" gradientUnits="userSpaceOnUse" x1="6.27" y1="34.86" x2="87.72" y2="13.24" gradientTransform="translate(-2.64 -18.48)"/></defs><rect width="10.57" height="10.66" x="2.66" y="18.48" ry="1.37" fill="#3dbdaa"/><rect width="10.57" height="10.66" x="15.88" y="18.52" ry="1.37" fill="#3dbdaa"/><rect width="10.57" height="10.66" x="29.11" y="18.52" ry="1.37" fill="#3dbdaa"/><circle cx="33.87" cy="18.56" r=".79" fill="#666"/><circle cx="7.41" cy="18.56" r=".79" fill="#666"/><circle cx="20.64" cy="18.56" r=".79" fill="#666"/><path d="M7.38 18.54c.03-2.63-3.41-2.66-3.41-5.31" fill="none" stroke="#999" stroke-width=".86" stroke-linecap="round"/><path d="M20.64 18.56c0-2.91-15.35-1.36-15.35-5.33" fill="none" stroke="#999" stroke-width=".86" stroke-linecap="round"/><path d="M33.87 18.56c0-3.97-27.26-2.68-27.26-5.33" fill="none" stroke="#999" stroke-width=".86" stroke-linecap="round"/><rect width="68.79" height="10.58" x="2.65" y="2.68" ry="1.37" fill="url(#b)"/><rect width="15.35" height="9.51" x="3.18" y="3.21" ry=".9" fill="#78a2d4"/><rect width="9.26" height="9.51" x="19.85" y="3.2" ry=".9" fill="#eaa577"/><rect width="9.26" height="9.51" x="29.64" y="3.22" ry=".9" fill="#eaa577"/><rect width="9.26" height="9.51" x="39.43" y="3.22" ry=".9" fill="#eaa577"/><rect width="9.26" height="9.51" x="49.22" y="3.21" ry=".9" fill="#eaa577"/><circle cx="62.84" cy="7.97" r=".66" fill="#eaa577"/><circle cx="64.7" cy="7.97" r=".66" fill="#eaa577"/><circle cx="66.55" cy="7.97" r=".66" fill="#eaa577"/></svg>
///
/// Similar in principle to `Arc<[T]>`. It can be converted into a `Vector<T>` for
/// free if there is only a single reference to the RefCountedVector alive.
///
/// # Copy-on-write "Immutable" vectors
///
/// This type contains mutable methods like `push` and `pop`. These internally allocate a new buffer
/// if the buffer is not unique (there are more than one reference to it). When there is a single reference,
/// these mutable operation simply update the existing buffer.
///
/// In other words, this type behaves like an [immutable (or persistent) data structure](https://en.wikipedia.org/wiki/Persistent_data_structure)
/// Actual mutability only happens under the hood as an optimization when a single reference exists.
#[repr(transparent)]
pub struct RefCountedVector<T, R: RefCount, A: Allocator = Global> {
    pub(crate) inner: HeaderBuffer<T, R, A>,
}

impl<T, R: RefCount> RefCountedVector<T, R, Global> {
    /// Creates an empty shared vector.
    ///
    /// This does not allocate memory if the alignment of T is lower or equal
    /// to 64 bytes.
    #[inline]
    pub fn new() -> RefCountedVector<T, R, Global> {
        Self::try_with_capacity_in(0, Global).unwrap()
    }

    /// Constructs a new, empty vector with at least the specified capacity.
    #[inline]
    pub fn with_capacity(cap: usize) -> RefCountedVector<T, R, Global> {
        Self::try_with_capacity_in(cap, Global).unwrap()
    }

    /// Clones the contents of a slice into a new vector.
    #[inline]
    pub fn from_slice(slice: &[T]) -> RefCountedVector<T, R, Global>
    where
        T: Clone,
    {
        Self::try_from_slice_in(slice, Global).unwrap()
    }
}

impl<T, R: RefCount, A: Allocator> RefCountedVector<T, R, A> {
    /// Creates an empty shared vector.
    ///
    /// This does not allocate memory if all of the following requirements
    /// are met:
    /// - the allocator A is a zero-sized type,
    /// - the allocator A does not implement `Drop`,
    /// - align_of::<T>() <= 64.
    pub fn new_in(allocator: A) -> Self {
        Self::try_with_capacity_in(0, allocator).unwrap()
    }

    /// Creates an empty pre-allocated vector with a given storage capacity.
    pub fn with_capacity_in(cap: usize, allocator: A) -> Self {
        Self::try_with_capacity_in(cap, allocator).unwrap()
    }

    /// Tries to construct a new, empty vector with at least the specified capacity.
    #[inline]
    pub fn try_with_capacity_in(cap: usize, allocator: A) -> Result<Self, AllocError> {
        raw::assert_ref_count_layout::<R>();

        if cap == 0 {
            // Empty vectors don't need any storage, they can all point to the same
            // immortal header instead of allocating one.
            let empty = raw::shared_empty_header::<T, R, A>();
            if !empty.is_null() {
                // `shared_empty_header` only returns a non-null pointer for allocators
                // that have nothing to store and nothing to drop.
                debug_assert!(!mem::needs_drop::<A>());
                drop(allocator);

                return Ok(RefCountedVector {
                    inner: unsafe { HeaderBuffer::from_raw(NonNull::new_unchecked(empty)) },
                });
            }
        }

        unsafe {
            let (ptr, cap) = raw::allocate_header_buffer::<T, A>(cap, &allocator)?;

            ptr::write(
                ptr.cast().as_ptr(),
                raw::Header {
                    vec: raw::VecHeader {
                        cap: cap as BufferSize,
                        len: 0,
                    },
                    ref_count: R::new(1),
                    allocator,
                },
            );

            Ok(RefCountedVector {
                inner: HeaderBuffer::from_raw(ptr.cast()),
            })
            }
    }

    pub fn try_from_slice_in(slice: &[T], allocator: A) -> Result<Self, AllocError> where T: Clone {
        let mut v = Self::try_with_capacity_in(slice.len(), allocator)?;

        // An empty vector has no buffer of its own to write to.
        if !slice.is_empty() {
            unsafe {
                raw::extend_from_slice_assuming_capacity(v.data_ptr(), v.vec_header_mut(), slice);
            }
        }

        Ok(v)
    }

    /// Returns `true` if the vector contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.vec_header().len == 0
    }

    /// Returns the number of elements in the vector, also referred to as its ‘length’.
    #[inline]
    pub fn len(&self) -> usize {
        self.vec_header().len as usize
    }

    /// Returns the total number of elements the vector can hold without reallocating.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.vec_header().cap as usize
    }

    /// Returns number of elements that can be added without reallocating.
    #[inline]
    pub fn remaining_capacity(&self) -> usize {
        let h = self.vec_header();
        (h.cap - h.len) as usize
    }

    /// Returns a reference to the underlying allocator.
    pub fn allocator(&self) -> &A {
        self.inner.allocator()
    }

    /// Creates a new reference without allocating.
    ///
    /// Equivalent to `Clone::clone`.
    #[inline]
    pub fn new_ref(&self) -> Self {
        unsafe {
            self.inner.add_ref();
            RefCountedVector {
                inner: HeaderBuffer::from_raw(self.inner.header)
            }
        }
    }

    /// Extracts a slice containing the entire vector.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe {
            core::slice::from_raw_parts(self.data_ptr(), self.len())
        }
    }

    /// Returns true if this is the only existing handle to the buffer.
    ///
    /// When this function returns true, mutable methods and converting to a `Vector`
    /// is very fast (does not involve additional memory allocations or copies).
    ///
    /// Vectors that were created empty don't have a buffer of their own: they all
    /// point to a shared header with a capacity of zero, so this returns false for
    /// them until they are given some storage.
    #[inline]
    pub fn is_unique(&self) -> bool {
        unsafe { self.inner.as_ref().ref_count.get() == 1 }
    }

    /// Clears the vector, removing all values.
    pub fn clear(&mut self)
    where
        A: Clone,
    {
        if self.is_unique() {
            unsafe {
                raw::clear(self.data_ptr(), self.vec_header_mut());
            }
            return;
        }

        *self =
            Self::try_with_capacity_in(self.capacity(), self.inner.allocator().clone()).unwrap();
    }

    /// Returns true if the two vectors share the same underlying storage.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.inner.header == other.inner.header
    }

    /// Allocates a duplicate of this buffer (infallible).
    pub fn copy_buffer(&self) -> Self
    where
        T: Copy,
        A: Clone,
    {
        self.try_copy_buffer().unwrap()
    }

    /// Tries to allocate a duplicate of this buffer.
    pub fn try_copy_buffer(&self) -> Result<Self, AllocError>
    where
        T: Copy,
        A: Clone,
    {
        unsafe {
            let header = self.inner.as_ref();
            let len = header.vec.len;
            let cap = header.vec.cap;

            if len > cap {
                return Err(AllocError);
            }

            let allocator = header.allocator.clone();
            let mut clone = Self::try_with_capacity_in(cap as usize, allocator)?;

            if len > 0 {
                core::ptr::copy_nonoverlapping(self.data_ptr(), clone.data_ptr(), len as usize);
                clone.vec_header_mut().len = len;
            }

            Ok(clone)
        }
    }

    #[inline]
    pub fn data_ptr(&self) -> *mut T {
        unsafe { (self.inner.as_ptr() as *mut u8).add(raw::header_size::<raw::Header<R, A>, T>()) as *mut T }
    }

    // SAFETY: call this only if the vector is unique.
    //
    // In particular this must not be called on a vector that points to the shared
    // empty header: that header is immortal, shared between threads and lives in
    // memory we don't own, so we must not even form a mutable reference to it.
    pub(crate) unsafe fn vec_header_mut(&mut self) -> &mut raw::VecHeader {
        debug_assert!(!self.inner.is_shared_empty());
        &mut self.inner.as_mut().vec
    }

    pub(crate) fn vec_header(&self) -> &raw::VecHeader {
        unsafe { &self.inner.as_ref().vec }
    }
}

/// Mutable methods that can cause the vector to be cloned and therefore require both the items and
/// the allocator to be cloneable.
impl<T: Clone, R: RefCount, A: Allocator + Clone> RefCountedVector<T, R, A> {
    /// Converts this RefCountedVector into an immutable one, allocating a new copy if there are other references.
    #[inline]
    pub fn into_unique(mut self) -> Vector<T, A> {
        self.ensure_unique();

        unsafe {
            let header = self.vec_header().clone();
            // The shared empty header is not a buffer we can hand over, but there is
            // nothing to hand over either since it holds no items.
            let data = if self.inner.is_shared_empty() {
                NonNull::dangling()
            } else {
                NonNull::new_unchecked(self.data_ptr())
            };
            let allocator = ptr::read(&self.inner.as_ref().allocator);

            mem::forget(self);

            Vector {
                raw: RawVector {
                    data,
                    header,
                },
                allocator,
            }
        }
    }

    /// Appends an element to the back of a collection.
    ///
    /// # Panics
    ///
    /// Panics if the new capacity exceeds `u32::MAX` bytes.
    pub fn push(&mut self, val: T) {
        self.reserve(1);
        unsafe {
            raw::push_assuming_capacity(self.data_ptr(), &mut self.vec_header_mut(), val);
        }
    }

    /// Removes the last element from the vector and returns it, or `None` if it is empty.
    pub fn pop(&mut self) -> Option<T> {
        // Bail out before `ensure_unique`: there is nothing to remove and an empty
        // vector may not have a buffer of its own to mutate.
        if self.is_empty() {
            return None;
        }

        self.ensure_unique();

        unsafe {
            raw::pop(self.data_ptr(), &mut self.vec_header_mut())
        }
    }

    /// Removes an element from the vector and returns it.
    ///
    /// The removed element is replaced by the last element of the vector.
    ///
    /// # Panics
    ///
    /// Panics if index is out of bounds.
    #[inline]
    pub fn swap_remove(&mut self, idx: usize) -> T {
        self.ensure_unique();

        let len = self.len();
        assert!(idx < len);

        unsafe {
            let data_ptr = self.data_ptr();
            let ptr = data_ptr.add(idx);
            let item = ptr::read(ptr);

            let last_idx = len - 1;
            if idx != last_idx {
                let last_ptr = data_ptr.add(last_idx);
                ptr::write(ptr, ptr::read(last_ptr));
            }

            self.vec_header_mut().len = last_idx as BufferSize;

            item
        }
    }

    /// Appends an element if there is sufficient spare capacity, otherwise an error is returned
    /// with the element.
    ///
    /// Like other mutable operations, this method may reallocate if the vector is not unique.
    /// However it will not reallocate when there’s insufficient capacity.
    /// The caller should use reserve or try_reserve to ensure that there is enough capacity.
    pub fn push_within_capacity(&mut self, val: T) -> Result<(), T> {
        if self.remaining_capacity() == 0 {
            return Err(val);
        }

        self.ensure_unique();
        unsafe {
            raw::push_assuming_capacity(self.data_ptr(), &mut self.vec_header_mut(), val);
        }

        Ok(())
    }

    /// Clones and appends the contents of the slice to the back of a collection.
    pub fn extend_from_slice(&mut self, slice: &[T]) {
        // Bail out before `reserve`: an empty vector may not have a buffer of its
        // own to mutate.
        if slice.is_empty() {
            return;
        }

        self.reserve(slice.len());
        unsafe {
            raw::extend_from_slice_assuming_capacity(self.data_ptr(), self.vec_header_mut(), slice);
        }
    }

    /// Appends the contents of an iterator to the back of a collection.
    pub fn extend(&mut self, data: impl IntoIterator<Item = T>) {
        let mut iter = data.into_iter();

        let (min, max) = iter.size_hint();
        self.reserve(max.unwrap_or(min));

        // If the size hint was zero we may still be pointing to the shared empty
        // header, which has no spare capacity and must not be mutated. Fall back to
        // pushing the items one by one, which allocates a buffer as needed.
        if self.remaining_capacity() > 0 {
            unsafe {
                if raw::extend_within_capacity(self.data_ptr(), self.vec_header_mut(), &mut iter) {
                    return;
                }
            }
        }

        for item in iter {
            self.push(item);
        }
    }

    /// Ensures this shared vector uniquely owns its storage, allocating a new copy
    /// If there are other references to it.
    ///
    /// In principle this is mostly useful internally to provide safe mutable methods
    /// as it does not observaly affect most of the shared vector behavior, however
    /// it has a few niche use cases, for example to provoke copies earlier for more
    /// predictable performance or in some unsafe endeavors.
    ///
    /// Note that a vector with a capacity of zero has no storage of its own to begin
    /// with (it points to a shared empty header), so this is a no-op for these and
    /// `is_unique` still returns false afterwards.
    #[inline]
    pub fn ensure_unique(&mut self) {
        if !self.is_unique() {
            *self = self.try_clone_buffer(None).unwrap();
        }
    }

    /// Extracts a mutable slice containing the entire vector.
    ///
    /// Like other mutable methods, this will clone the vector's storage
    /// if it is not unique to ensure safe mutations.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T]
    where
        T: Clone,
        A: Clone,
    {
        self.ensure_unique();
        unsafe {
            core::slice::from_raw_parts_mut(self.data_ptr(), self.len())
        }
    }

    /// Allocates a duplicate of this buffer (infallible).
    pub fn clone_buffer(&self) -> Self
    where
        T: Clone,
        A: Clone,
    {
        self.try_clone_buffer(None).unwrap()
    }

    fn try_clone_buffer(&self, new_cap: Option<BufferSize>) -> Result<Self, AllocError>
    where
        T: Clone,
        A: Clone,
    {
        unsafe {
            let header = self.inner.as_ref();
            let len = header.vec.len;
            let cap = if let Some(cap) = new_cap {
                cap
            } else {
                header.vec.cap
            };
            let allocator = header.allocator.clone();

            if len > cap {
                return Err(AllocError);
            }

            let mut clone = Self::try_with_capacity_in(cap as usize, allocator)?;

            // An empty clone has no buffer of its own to write to.
            if len > 0 {
                raw::extend_from_slice_assuming_capacity(
                    clone.data_ptr(),
                    clone.vec_header_mut(),
                    self.as_slice()
                );
            }

            Ok(clone)
        }
    }

    /// Ensures the vector can be safely mutated and has enough extra capacity to
    /// add `additional` more items.
    ///
    /// This will allocate new storage for the vector if the vector is not unique or if
    /// the capacity is not sufficient to accomodate `self.len() + additional` items.
    /// The vector may reserve more space to speculatively avoid frequent reallocations.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        let is_unique = self.is_unique();
        let enough_capacity = self.remaining_capacity() >= additional;

        if !is_unique || !enough_capacity {
            // Hopefully the least common case.
            self.try_realloc_additional(is_unique, enough_capacity, additional)
                .unwrap();
        }
    }

    /// Tries to reserve at least `additional` extra elements to be inserted in the given vector.
    ///
    /// The vector may reserve more space to speculatively avoid frequent reallocations.
    /// After calling try_reserve, capacity will be greater than or equal to `self.len() + additional`
    /// if it returns `Ok(())`.
    /// Does nothing if capacity is already sufficient. This method preserves the contents even if an
    /// error occurs.
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AllocError> {
        let is_unique = self.is_unique();
        let enough_capacity = self.remaining_capacity() >= additional;

        if !is_unique || !enough_capacity {
            // Hopefully the least common case.
            self.try_realloc_additional(is_unique, enough_capacity, additional)?;
        }

        Ok(())
    }

    /// Reserves the minimum capacity for at least `additional` elements to be inserted in the given vector.
    ///
    /// Unlike `reserve`, this will not deliberately over-allocate to speculatively avoid frequent allocations.
    /// After calling `try_reserve_exact`, capacity will be greater than or equal to `self.len() + additional` if
    /// it returns `Ok(())`.
    /// This will also allocate if the vector is not unique.
    /// Does nothing if the capacity is already sufficient and the vector is unique.
    ///
    /// Note that the allocator may give the collection more space than it requests. Therefore, capacity can not
    /// be relied upon to be precisely minimal. Prefer `try_reserve` if future insertions are expected.
    pub fn reserve_exact(&mut self, additional: usize) {
        self.try_reserve_exact(additional).unwrap();
    }

    /// Tries to reserve the minimum capacity for at least `additional` elements to be inserted in the given vector.
    ///
    /// Unlike `try_reserve`, this will not deliberately over-allocate to speculatively avoid frequent allocations.
    /// After calling `reserve_exact`, capacity will be greater than or equal to `self.len() + additional`.
    /// This will also allocate if the vector is not unique.
    /// Does nothing if the capacity is already sufficient and the vector is unique.
    ///
    /// Note that the allocator may give the collection more space than it requests. Therefore, capacity can not
    /// be relied upon to be precisely minimal. Prefer `try_reserve` if future insertions are expected.
    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), AllocError> {
        let is_unique = self.is_unique();
        let enough_capacity = self.remaining_capacity() >= additional;

        if !is_unique || !enough_capacity {
            // Hopefully the least common case.
            self.try_realloc_with_capacity(is_unique, self.len().saturating_add(additional))?;
        }

        Ok(())
    }

    /// Shrinks the capacity of the vector with a lower bound.
    ///
    /// The capacity will remain at least as large as both the length and the supplied value.
    /// If the current capacity is less than the lower limit, this is a no-op.
    pub fn shrink_to(&mut self, min_capacity: usize) {
        let min_capacity = min_capacity.max(self.len());
        if self.capacity() <= min_capacity {
            return;
        }

        let is_unique = self.is_unique();
        self.try_realloc_with_capacity(is_unique, min_capacity)
            .unwrap();
    }

    /// Shrinks the capacity of the vector as much as possible.
    pub fn shrink_to_fit(&mut self) {
        self.shrink_to(self.len())
    }

    /// Moves all the elements of `other` into `self`, leaving `other` empty.
    ///
    /// If `other is not unique, the elements are cloned instead of moved.
    pub fn append(&mut self, other: &mut Self) {
        // Bail out before `reserve`: there is nothing to move and an empty vector may
        // not have a buffer of its own to mutate.
        if other.is_empty() {
            return;
        }

        self.reserve(other.len());

        unsafe {
            if other.is_unique() {
                // Fast path: memcpy
                raw::move_data(
                     other.data_ptr(), &mut other.inner.header.as_mut().vec,
                     self.data_ptr(), &mut self.inner.as_mut().vec,
                )
            } else {
                // Slow path, clone each item.
                raw::extend_from_slice_assuming_capacity(self.data_ptr(), self.vec_header_mut(), other.as_slice());

                *other =
                    Self::try_with_capacity_in(other.capacity(), self.inner.allocator().clone())
                        .unwrap();
            }
        }
    }

    #[cold]
    fn try_realloc_additional(
        &mut self,
        is_unique: bool,
        enough_capacity: bool,
        additional: usize,
    ) -> Result<(), AllocError> {
        let new_cap = if enough_capacity {
            self.capacity()
        } else {
            grow_amortized(self.len(), additional)
        };

        self.try_realloc_with_capacity(is_unique, new_cap)
    }

    #[cold]
    fn try_realloc_with_capacity(
        &mut self,
        is_unique: bool,
        new_cap: usize,
    ) -> Result<(), AllocError> {
        debug_assert!(new_cap >= self.len());

        let allocator = self.inner.allocator().clone();

        if new_cap == 0 && !raw::shared_empty_header::<T, R, A>().is_null() {
            // Shrinking all the way down: hand the vector back to the shared empty
            // header, releasing the current buffer if we own the last reference to it.
            *self = Self::try_with_capacity_in(0, allocator)?;
            return Ok(());
        }

        // Note: a capacity of zero means the vector points to the shared empty header
        // which must not be reallocated (it is also never unique).
        if is_unique && self.capacity() > 0 {
            // The buffer is not large enough, we'll have to create a new one, however we
            // know that we have the only reference to it so we'll move the data with
            // a simple memcpy instead of cloning it.

            unsafe {
                use crate::raw::{buffer_layout, Header};
                let old_cap = self.capacity();
                let old_header = self.inner.header;
                let old_layout = buffer_layout::<Header<R, A>, T>(old_cap).unwrap();
                let new_layout = buffer_layout::<Header<R, A>, T>(new_cap).unwrap();

                let new_alloc = if new_layout.size() >= old_layout.size() {
                    allocator.grow(old_header.cast(), old_layout, new_layout)
                } else {
                    allocator.shrink(old_header.cast(), old_layout, new_layout)
                }?;

                self.inner.header = new_alloc.cast();
                self.inner.as_mut().vec.cap = new_cap as BufferSize;

                return Ok(());
            }
        }

        // The slowest path, we pay for both the new allocation and the need to clone
        // each item one by one.
        let mut new_vec = Self::try_with_capacity_in(new_cap, allocator)?;
        if !self.is_empty() {
            unsafe {
                // `new_vec` was just created with a capacity of at least `self.len()`
                // items and, being non-empty, it has a buffer of its own.
                raw::extend_from_slice_assuming_capacity(
                    new_vec.data_ptr(),
                    new_vec.vec_header_mut(),
                    self.as_slice(),
                );
            }
        }

        mem::swap(self, &mut new_vec);

        Ok(())
    }


    // TODO: remove this one?
    /// Returns the concatenation of two vectors.
    pub fn concatenate(mut self, mut other: Self) -> Self
    where
        T: Clone,
        A: Clone,
    {
        self.append(&mut other);

        self
    }
}

impl<T, R: RefCount, A: Allocator> Drop for RefCountedVector<T, R, A> {
    fn drop(&mut self) {
        unsafe {
            if self.inner.release_ref() {
                let header = self.vec_header().clone();
                // See the implementation of std Arc for the need to use this fence. Note that
                // we only need it for the atomic reference counted version but I don't expect
                // this to make a measurable difference.
                core::sync::atomic::fence(Ordering::Acquire);

                raw::drop_items(self.data_ptr(), header.len);
                raw::dealloc::<T, R, A>(self.inner.header, header.cap);
            }
        }
    }
}


// The allocator is stored in the buffer, next to the items, so it needs the same bounds
// as them: references on several threads use the same allocator, and the last one to go
// away drops it, whichever thread it is on. `Arc` only needs `A: Send` because each `Arc`
// has its own allocator.
unsafe impl<T: Send + Sync, A: Allocator + Send + Sync> Send for AtomicSharedVector<T, A> {}

unsafe impl<T: Send + Sync, A: Allocator + Send + Sync> Sync for AtomicSharedVector<T, A> {}

impl<T, R: RefCount, A: Allocator> Clone for RefCountedVector<T, R, A> {
    fn clone(&self) -> Self {
        self.new_ref()
    }
}

impl<T: PartialEq<T>, R: RefCount, A: Allocator> PartialEq<RefCountedVector<T, R, A>>
    for RefCountedVector<T, R, A>
{
    fn eq(&self, other: &Self) -> bool {
        self.ptr_eq(other) || self.as_slice() == other.as_slice()
    }
}

impl<T: PartialEq<T>, R: RefCount, A: Allocator> PartialEq<&[T]> for RefCountedVector<T, R, A> {
    fn eq(&self, other: &&[T]) -> bool {
        self.as_slice() == *other
    }
}

impl<T: Eq, R: RefCount, A: Allocator> Eq for RefCountedVector<T, R, A> {}

impl<T, R: RefCount, A: Allocator> AsRef<[T]> for RefCountedVector<T, R, A> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, R: RefCount> Default for RefCountedVector<T, R, Global> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, R: RefCount> FromIterator<T> for RefCountedVector<T, R, Global> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Vector::from_iter(iter).into_shared_with_ref_count()
    }
}

impl<'a, T, R: RefCount, A: Allocator> IntoIterator for &'a RefCountedVector<T, R, A> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;
    fn into_iter(self) -> core::slice::Iter<'a, T> {
        self.as_slice().iter()
    }
}

impl<'a, T: Clone, R: RefCount, A: Allocator + Clone> IntoIterator
    for &'a mut RefCountedVector<T, R, A>
{
    type Item = &'a mut T;
    type IntoIter = core::slice::IterMut<'a, T>;
    fn into_iter(self) -> core::slice::IterMut<'a, T> {
        self.as_mut_slice().iter_mut()
    }
}

impl<T, R, A, I> Index<I> for RefCountedVector<T, R, A>
where
    R: RefCount,
    A: Allocator,
    I: core::slice::SliceIndex<[T]>,
{
    type Output = <I as core::slice::SliceIndex<[T]>>::Output;
    fn index(&self, index: I) -> &Self::Output {
        self.as_slice().index(index)
    }
}

impl<T, R, A, I> IndexMut<I> for RefCountedVector<T, R, A>
where
    T: Clone,
    R: RefCount,
    A: Allocator + Clone,
    I: core::slice::SliceIndex<[T]>,
{
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        self.as_mut_slice().index_mut(index)
    }
}

impl<T, R: RefCount, A: Allocator> Deref for RefCountedVector<T, R, A> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Clone, R: RefCount, A: Allocator + Clone> DerefMut for RefCountedVector<T, R, A> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: core::hash::Hash, R: RefCount, A: Allocator> core::hash::Hash for RefCountedVector<T, R, A> {
    fn hash<H>(&self, state: &mut H) where H: core::hash::Hasher {
        self.as_slice().hash(state)
    }
}

impl<T: Debug, R: RefCount, A: Allocator> Debug for RefCountedVector<T, R, A> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> Result<(), core::fmt::Error> {
        self.as_slice().fmt(f)
    }
}

impl<T: Clone, A: Allocator + Clone> From<Vector<T, A>> for SharedVector<T, A> {
    fn from(vector: Vector<T, A>) -> Self {
        vector.into_shared()
    }
}

impl<T: Clone, A: Allocator + Clone> From<Vector<T, A>> for AtomicSharedVector<T, A> {
    fn from(vector: Vector<T, A>) -> Self {
        vector.into_shared_atomic()
    }
}

// In order to give us a chance to catch leaks and double-frees, test with values that implement drop.
#[cfg(test)]
fn num(val: u32) -> Box<u32> {
    Box::new(val)
}

#[test]
fn basic_shared() {
    basic_shared_impl::<DefaultRefCount>();
    basic_shared_impl::<AtomicRefCount>();

    fn basic_shared_impl<R: RefCount>() {
        let mut a: RefCountedVector<Box<u32>, R> = RefCountedVector::with_capacity(64);
        a.push(num(1));
        a.push(num(2));

        let mut b = a.new_ref();
        b.push(num(4));

        a.push(num(3));

        assert_eq!(a.as_slice(), &[num(1), num(2), num(3)]);
        assert_eq!(b.as_slice(), &[num(1), num(2), num(4)]);

        let popped = a.pop();
        assert_eq!(a.as_slice(), &[num(1), num(2)]);
        assert_eq!(popped, Some(num(3)));

        let mut b2 = b.new_ref();
        let popped = b2.pop();
        assert_eq!(b2.as_slice(), &[num(1), num(2)]);
        assert_eq!(popped, Some(num(4)));

        println!("concatenate");
        let c = a.concatenate(b2);
        assert_eq!(c.as_slice(), &[num(1), num(2), num(1), num(2)]);
    }
}

#[test]
fn empty_buffer() {
    let _: AtomicSharedVector<u32> = AtomicSharedVector::new();
    let _: AtomicSharedVector<u32> = AtomicSharedVector::new();

    let _: SharedVector<()> = SharedVector::new();
    let _: SharedVector<()> = SharedVector::new();

    let _: AtomicSharedVector<()> = AtomicSharedVector::new();
    let _: AtomicSharedVector<()> = AtomicSharedVector::new();

    let _: Vector<()> = Vector::new();
}

#[test]
#[rustfmt::skip]
fn grow() {
    let mut a = Vector::with_capacity(0);

    a.push(num(1));
    a.push(num(2));
    a.push(num(3));

    a.extend_from_slice(&[num(4), num(5), num(6), num(7), num(8), num(9), num(10), num(12), num(12), num(13), num(14), num(15), num(16), num(17), num(18)]);

    assert_eq!(
        a.as_slice(),
        &[num(1), num(2), num(3), num(4), num(5), num(6), num(7), num(8), num(9), num(10), num(12), num(12), num(13), num(14), num(15), num(16), num(17), num(18)]
    );

    let mut b = SharedVector::new();
    b.push(num(1));
    b.push(num(2));
    b.push(num(3));

    assert_eq!(b.as_slice(), &[num(1), num(2), num(3)]);

    let mut b = AtomicSharedVector::new();
    b.push(num(1));
    b.push(num(2));
    b.push(num(3));

    assert_eq!(b.as_slice(), &[num(1), num(2), num(3)]);
}

#[test]
fn eq_and_hash() {
    use std::collections::HashMap;

    let mut map: HashMap<AtomicSharedVector<Box<u32>>, u32> = HashMap::new();
    map.insert((0..3).map(num).collect(), 1);
    map.insert((0..2).map(num).collect(), 2);

    let key: AtomicSharedVector<Box<u32>> = (0..3).map(num).collect();
    assert_eq!(map.get(&key), Some(&1));
    // Distinct buffers with the same contents hash and compare equal.
    assert!(!key.ptr_eq(map.keys().find(|k| **k == key).unwrap()));

    let mut set: std::collections::HashSet<SharedVector<u32>> = std::collections::HashSet::new();
    set.insert(SharedVector::from_slice(&[1, 2]));
    assert!(set.contains(&SharedVector::from_slice(&[1, 2])));
    assert!(!set.contains(&SharedVector::from_slice(&[1, 3])));
}

#[test]
fn ensure_unique_empty() {
    let mut v: SharedVector<u32> = SharedVector::new();
    v.ensure_unique();
}


#[test]
fn shrink_to_zero() {
    let mut v: SharedVector<u32> = SharedVector::new();
    v.shrink_to(0);
}

#[test]
fn empty_vectors_share_a_single_header() {
    fn check<R: RefCount>() {
        let a: RefCountedVector<Box<u32>, R> = RefCountedVector::new();
        let b: RefCountedVector<Box<u32>, R> = RefCountedVector::with_capacity(0);
        let c: RefCountedVector<Box<u32>, R> = RefCountedVector::from_slice(&[]);
        let d: RefCountedVector<Box<u32>, R> = Vector::new().into_shared_with_ref_count();
        let e: RefCountedVector<Box<u32>, R> = RefCountedVector::new_in(Global);

        for v in [&a, &b, &c, &d, &e] {
            assert!(v.ptr_eq(&a));
            assert_eq!(v.capacity(), 0);
            assert_eq!(v.len(), 0);
            assert!(v.is_empty());
            assert!(v.as_slice().is_empty());
            // The shared header is never uniquely owned.
            assert!(!v.is_unique());
        }
    }

    check::<DefaultRefCount>();
    check::<AtomicRefCount>();

    // Both reference counting schemes point to the same header, and the reference
    // count is left alone when handles are created and dropped.
    let a: SharedVector<u32> = SharedVector::new();
    let b: AtomicSharedVector<u32> = AtomicSharedVector::new();
    assert_eq!(a.inner.header.as_ptr() as usize, b.inner.header.as_ptr() as usize);

    let count = unsafe { a.inner.as_ref().ref_count.get() };
    {
        let _clones = (a.new_ref(), a.new_ref(), b.new_ref());
        assert_eq!(unsafe { a.inner.as_ref().ref_count.get() }, count);
    }
    assert_eq!(unsafe { a.inner.as_ref().ref_count.get() }, count);
}

#[test]
fn empty_vector_operations() {
    // Operations that don't need any storage must not write to the shared header,
    // and the ones that do must move the vector off of it.
    let mut v: SharedVector<Box<u32>> = SharedVector::new();

    v.clear();
    v.shrink_to_fit();
    v.reserve(0);
    v.reserve_exact(0);
    v.extend_from_slice(&[]);
    v.extend(std::iter::empty());
    v.extend((0..0).map(num));
    v.ensure_unique();
    assert_eq!(v.pop(), None);
    assert!(v.as_mut_slice().is_empty());
    assert_eq!(v.capacity(), 0);
    assert!(v.ptr_eq(&SharedVector::new()));

    // An empty vector can be turned into a unique one without allocating.
    let unique = v.new_ref().into_unique();
    assert_eq!(unique.capacity(), 0);
    assert!(unique.is_empty());

    v.push(num(0));
    assert!(v.capacity() >= 1);
    assert!(v.is_unique());
    assert_eq!(v.as_slice(), &[num(0)]);
    assert!(!v.ptr_eq(&SharedVector::new()));

    // Emptying a vector does not put it back on the shared header, it keeps its
    // capacity like `Vec` does.
    let mut v: SharedVector<Box<u32>> = SharedVector::new();
    v.extend_from_slice(&[num(1), num(2)]);
    let _other_ref = v.new_ref();
    v.clear();
    assert!(v.is_empty());
    assert!(v.capacity() >= 2);
    assert!(!v.ptr_eq(&SharedVector::new()));

    // Shrinking all the way back down does, though.
    v.shrink_to_fit();
    assert_eq!(v.capacity(), 0);
    assert!(v.ptr_eq(&SharedVector::new()));
}

#[test]
fn empty_vectors_on_multiple_threads() {
    // The shared header is not synchronized, it relies on never being written to.
    // Hammer it from several threads with both reference counting schemes.
    let threads: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(|| {
                for i in 0..1000u32 {
                    let a: AtomicSharedVector<u32> = AtomicSharedVector::new();
                    let b = a.new_ref();
                    assert!(a.is_empty() && b.is_empty());

                    // Non-atomic shared vectors can't be sent between threads but
                    // nothing prevents each thread from creating its own.
                    let c: SharedVector<u32> = SharedVector::new();
                    let d = c.clone();
                    assert!(c.ptr_eq(&d));

                    let mut e = a.new_ref();
                    e.push(i);
                    assert_eq!(e.as_slice(), &[i]);
                }
            })
        })
        .collect();

    for thread in threads {
        thread.join().unwrap();
    }

    let v: AtomicSharedVector<u32> = AtomicSharedVector::new();
    assert_eq!(unsafe { v.inner.as_ref().ref_count.get() }, i32::MAX);
}

#[test]
fn empty_vector_with_non_zero_sized_allocator() {
    // The shared header cannot store an allocator, so vectors using one that isn't
    // zero-sized still allocate a buffer of their own.
    #[derive(Clone)]
    struct TaggedAllocator(#[allow(dead_code)] u32);

    unsafe impl crate::alloc::Allocator for TaggedAllocator {
        fn allocate(&self, layout: core::alloc::Layout) -> Result<NonNull<[u8]>, AllocError> {
            Global.allocate(layout)
        }
        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: core::alloc::Layout) {
            Global.deallocate(ptr, layout)
        }
    }

    let a: SharedVector<u32, TaggedAllocator> = SharedVector::new_in(TaggedAllocator(1));
    let b: SharedVector<u32, TaggedAllocator> = SharedVector::new_in(TaggedAllocator(2));
    assert!(!a.ptr_eq(&b));
    assert!(a.is_unique());
    assert!(a.is_empty());

    let mut a = a;
    a.extend_from_slice(&[1, 2, 3]);
    assert_eq!(a.as_slice(), &[1, 2, 3]);
}

#[test]
fn empty_vector_of_over_aligned_items() {
    // Items that are more aligned than the shared header also fall back to allocating.
    #[repr(align(128))]
    #[derive(Clone, Debug, PartialEq)]
    struct OverAligned(u32);

    let a: SharedVector<OverAligned> = SharedVector::new();
    assert!(a.is_empty());
    assert!(a.as_slice().is_empty());

    let mut a = a;
    a.push(OverAligned(1));
    assert_eq!(a.as_slice(), &[OverAligned(1)]);

    // Items aligned to at most the shared header's alignment can use it.
    #[repr(align(64))]
    #[derive(Clone, Debug, PartialEq)]
    struct Aligned64(u32);

    let b: SharedVector<Aligned64> = SharedVector::new();
    assert!(b.ptr_eq(&SharedVector::new()));
    assert!(b.as_slice().is_empty());
    assert_eq!(b.as_slice().as_ptr() as usize % 64, 0);
}

#[test]
fn unique_after_drop_on_another_thread() {
    // Writing in place after the last other reference is gone must happen after that
    // reference's reads. Miri reports a data race if `is_unique` doesn't ensure it.
    let mut a: AtomicSharedVector<u32> = AtomicSharedVector::from_slice(&[1, 2, 3]);
    let ptr = a.data_ptr();
    let b = a.new_ref();

    let thread = std::thread::spawn(move || assert_eq!(b.as_slice(), &[1, 2, 3]));

    while !a.is_unique() {
        std::thread::yield_now();
    }

    a.as_mut_slice()[0] = 10;
    assert_eq!(a.as_slice(), &[10, 2, 3]);
    assert_eq!(a.data_ptr(), ptr);

    thread.join().unwrap();
}

#[test]
fn thread_safety_depends_on_the_allocator() {
    use core::cell::Cell;
    use core::marker::PhantomData;
    use std::sync::MutexGuard;

    struct Alloc<M>(#[allow(dead_code)] PhantomData<M>);

    unsafe impl<M> Allocator for Alloc<M> {
        fn allocate(&self, layout: core::alloc::Layout) -> Result<NonNull<[u8]>, AllocError> {
            Global.allocate(layout)
        }
        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: core::alloc::Layout) {
            Global.deallocate(ptr, layout)
        }
    }

    // Inherent constants are picked over the trait's when their bounds are met.
    trait NotThreadSafe {
        const SEND: bool = false;
        const SYNC: bool = false;
    }
    impl<T> NotThreadSafe for T {}
    struct Check<T>(#[allow(dead_code)] T);
    impl<T: Send> Check<T> {
        const SEND: bool = true;
    }
    impl<T: Sync> Check<T> {
        const SYNC: bool = true;
    }

    type Vector<M> = Check<AtomicSharedVector<u32, Alloc<M>>>;

    assert!(Vector::<u32>::SEND && Vector::<u32>::SYNC);

    // `Cell` is `Send` but not `Sync`.
    assert!(Check::<Alloc<Cell<u32>>>::SEND && !Check::<Alloc<Cell<u32>>>::SYNC);
    assert!(!Vector::<Cell<u32>>::SEND && !Vector::<Cell<u32>>::SYNC);

    // `MutexGuard` is `Sync` but not `Send`.
    type Guard = MutexGuard<'static, u32>;
    assert!(!Check::<Alloc<Guard>>::SEND && Check::<Alloc<Guard>>::SYNC);
    assert!(!Vector::<Guard>::SEND && !Vector::<Guard>::SYNC);
}
