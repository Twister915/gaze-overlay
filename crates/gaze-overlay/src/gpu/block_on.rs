//! Minimal `block_on` for wgpu's (natively immediately-ready) futures. No pollster.

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::Duration;

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Runs a future to completion on the current thread.
///
/// Parks between polls and also re-polls every few milliseconds, so a future that forgets to
/// wake (or relies on a device poll) cannot hang the caller forever.
pub fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => thread::park_timeout(Duration::from_millis(5)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn ready_future() {
        assert_eq!(block_on(async { 41 + 1 }), 42);
    }

    struct Flag {
        done: AtomicBool,
        waker: Mutex<Option<Waker>>,
    }

    struct WaitFlag(Arc<Flag>);

    impl Future for WaitFlag {
        type Output = &'static str;
        fn poll(self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            if self.0.done.load(Ordering::Acquire) {
                Poll::Ready("done")
            } else {
                *self.0.waker.lock().unwrap() = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }

    #[test]
    fn woken_from_another_thread() {
        let flag = Arc::new(Flag { done: AtomicBool::new(false), waker: Mutex::new(None) });
        let f2 = flag.clone();
        let t = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            f2.done.store(true, Ordering::Release);
            if let Some(w) = f2.waker.lock().unwrap().take() {
                w.wake();
            }
        });
        assert_eq!(block_on(WaitFlag(flag)), "done");
        t.join().unwrap();
    }

    #[test]
    fn never_woken_still_completes_by_repolling() {
        // A future that becomes ready without ever calling the waker.
        let flag = Arc::new(Flag { done: AtomicBool::new(false), waker: Mutex::new(None) });
        let f2 = flag.clone();
        let t = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            f2.done.store(true, Ordering::Release);
        });
        assert_eq!(block_on(WaitFlag(flag)), "done");
        t.join().unwrap();
    }

    #[test]
    fn nested_async_chain() {
        async fn add(a: u32, b: u32) -> u32 {
            a + b
        }
        let v = block_on(async {
            let x = add(1, 2).await;
            add(x, 3).await
        });
        assert_eq!(v, 6);
    }
}
