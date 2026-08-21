//! Minimal IDropTarget. The whole point of P0: find out whether OLE will
//! actually route a drag to a window that is click-through most of the time.
//!
//! Every callback is logged with a timestamp so we can reconstruct the exact
//! DragEnter/DragOver/Drop/DragLeave sequence after a fast drop, and see
//! whether a drop that "felt" like it landed on the dragon actually did.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use windows::core::{implement, Result, PCWSTR};
use windows::Win32::Foundation::{HWND, POINTL};
use windows::Win32::System::Com::{IDataObject, DVASPECT_CONTENT, FORMATETC, TYMED_HGLOBAL};
use windows::Win32::System::Memory::{GlobalLock, GlobalUnlock};
use windows::Win32::System::Ole::{
    IDropTarget, IDropTarget_Impl, ReleaseStgMedium, CF_HDROP, DROPEFFECT, DROPEFFECT_COPY,
    DROPEFFECT_NONE,
};
use windows::Win32::UI::Shell::{DragQueryFileW, HDROP};


use crate::log;

/// Shared state the drop target needs in order to answer "is the cursor over
/// the dragon right now?" and to report drag activity back to the app.
pub struct DropShared {
    /// Set while any OLE drag is hovering this window. This is the reliable,
    /// OLE-driven drag-state signal -- far better than guessing from a
    /// low-level mouse hook.
    pub drag_active: AtomicBool,
    /// Set for one frame after a successful drop, to trigger the colour flash.
    pub flash: AtomicBool,
    /// Cursor position, in screen coords, of the last DragOver.
    pub last_pt: std::sync::Mutex<(i32, i32)>,
    /// Callback: given a screen point, is it over a solid dragon pixel?
    pub hit_test: Box<dyn Fn(i32, i32) -> bool + Send + Sync>,
}

#[implement(IDropTarget)]
pub struct DragonDropTarget {
    shared: Arc<DropShared>,
    #[allow(dead_code)]
    hwnd: HWND,
    entered_over_sprite: RefCell<bool>,
}

impl DragonDropTarget {
    pub fn new(hwnd: HWND, shared: Arc<DropShared>) -> Self {
        Self { shared, hwnd, entered_over_sprite: RefCell::new(false) }
    }

    fn effect_for(&self, pt: &POINTL) -> DROPEFFECT {
        if (self.shared.hit_test)(pt.x, pt.y) {
            DROPEFFECT_COPY
        } else {
            // Off-sprite: refuse, so the user gets a "no drop" cursor rather
            // than a silent swallow. Note this does NOT fall through to the
            // window behind -- once OLE has picked us as the target, the
            // window underneath is out of the running for this drag.
            DROPEFFECT_NONE
        }
    }
}

/// Pull the file paths out of a CF_HDROP data object.
fn extract_paths(data: &IDataObject) -> Vec<String> {
    let mut out = Vec::new();
    let fmt = FORMATETC {
        cfFormat: CF_HDROP.0,
        ptd: std::ptr::null_mut(),
        dwAspect: DVASPECT_CONTENT.0,
        lindex: -1,
        tymed: TYMED_HGLOBAL.0 as u32,
    };
    unsafe {
        let mut medium = match data.GetData(&fmt) {
            Ok(m) => m,
            Err(e) => {
                log(&format!("  GetData(CF_HDROP) failed: {e:?}"));
                return out;
            }
        };
        let hglobal = medium.u.hGlobal;
        let ptr = GlobalLock(hglobal);
        if !ptr.is_null() {
            let hdrop = HDROP(ptr);
            // 0xFFFFFFFF asks DragQueryFileW for the file count rather than a path.
            let count = DragQueryFileW(hdrop, 0xFFFF_FFFF, None);
            for i in 0..count {
                let needed = DragQueryFileW(hdrop, i, None);
                let mut buf = vec![0u16; needed as usize + 1];
                let got = DragQueryFileW(hdrop, i, Some(&mut buf));
                if got > 0 {
                    out.push(String::from_utf16_lossy(&buf[..got as usize]));
                }
            }
            let _ = GlobalUnlock(hglobal);
        }
        // The callee owns the medium returned by GetData.
        ReleaseStgMedium(&mut medium);
    }
    out
}

impl IDropTarget_Impl for DragonDropTarget_Impl {
    fn DragEnter(
        &self,
        _data: windows::core::Ref<'_, IDataObject>,
        _key_state: windows::Win32::System::SystemServices::MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> Result<()> {
        self.shared.drag_active.store(true, Ordering::SeqCst);
        let over = (self.shared.hit_test)(pt.x, pt.y);
        *self.entered_over_sprite.borrow_mut() = over;
        log(&format!("DragEnter   at ({}, {})  over_sprite={}", pt.x, pt.y, over));
        unsafe { *effect = self.effect_for(pt) };
        Ok(())
    }

    fn DragOver(
        &self,
        _key_state: windows::Win32::System::SystemServices::MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> Result<()> {
        *self.shared.last_pt.lock().unwrap() = (pt.x, pt.y);
        unsafe { *effect = self.effect_for(pt) };
        Ok(())
    }

    fn DragLeave(&self) -> Result<()> {
        self.shared.drag_active.store(false, Ordering::SeqCst);
        log("DragLeave");
        Ok(())
    }

    fn Drop(
        &self,
        data: windows::core::Ref<'_, IDataObject>,
        _key_state: windows::Win32::System::SystemServices::MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> Result<()> {
        self.shared.drag_active.store(false, Ordering::SeqCst);
        let over = (self.shared.hit_test)(pt.x, pt.y);
        log(&format!("DROP        at ({}, {})  over_sprite={}", pt.x, pt.y, over));

        if !over {
            log("  -> rejected: not over a solid dragon pixel");
            unsafe { *effect = DROPEFFECT_NONE };
            return Ok(());
        }

        if let Some(d) = data.as_ref() {
            let paths = extract_paths(d);
            log(&format!("  -> {} path(s) captured:", paths.len()));
            for p in &paths {
                log(&format!("       {p}"));
            }
            self.shared.flash.store(true, Ordering::SeqCst);
        } else {
            log("  -> no IDataObject supplied");
        }
        unsafe { *effect = DROPEFFECT_COPY };
        Ok(())
    }
}

// Silence an unused-import warning when building without the shell helpers.
#[allow(dead_code)]
fn _unused(_: PCWSTR) {}
