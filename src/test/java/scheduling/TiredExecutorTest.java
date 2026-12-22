package scheduling;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.Collections;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

class TiredExecutorTest {

    @Test  //רשימה של 20 ובודק שהכל רץ בדיוק פעם אחת
    void submitAllRunsAllTasksExactlyOnce() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(4);
        try {
            int numTasks = 20;
            AtomicInteger[] counts = new AtomicInteger[numTasks];
            List<Runnable> tasks = new ArrayList<>();

            for (int i = 0; i < numTasks; i++) {
                counts[i] = new AtomicInteger(0);
                final int idx = i;
                tasks.add(() -> counts[idx].incrementAndGet());
            }

            executor.submitAll(tasks);

            for (int i = 0; i < numTasks; i++) {
                assertEquals(1, counts[i].get());
            }
        } finally {
            executor.shutdown();
        }
    }


    @Test //רשימה ריקה
    void submitAllHandlesEmptyAndSingleTask() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(4);
        try {
            executor.submitAll(Collections.emptyList());

            AtomicInteger ran = new AtomicInteger(0);
            executor.submitAll(Collections.singletonList(() -> ran.incrementAndGet()));

            assertEquals(1, ran.get());
        } finally {
            executor.shutdown();
        }
    }

    // משימה שנכשלת, בודק שהשגיאה נזרקת ושלא רץ שום דבר אחר
    @Test
    void submitAllCancelsOnFailureAndRecovers() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(1);
        try {
            RuntimeException cause = new RuntimeException("boom");
            AtomicInteger ranAfterFailure = new AtomicInteger(0);

            List<Runnable> failingBatch = Arrays.asList(
                    () -> { throw cause; },
                    () -> ranAfterFailure.incrementAndGet(),
                    () -> ranAfterFailure.incrementAndGet()
            );

            TaskFailedException ex = assertThrows(
                    TaskFailedException.class,
                    () -> executor.submitAll(failingBatch)
            );
            assertSame(cause, ex.getCause());
            assertEquals(0, ranAfterFailure.get());

            AtomicInteger recovered = new AtomicInteger(0);
            executor.submitAll(Arrays.asList(
                    () -> recovered.incrementAndGet(),
                    () -> recovered.incrementAndGet()
            ));
            assertEquals(2, recovered.get());
        } finally {
            executor.shutdown();
        }
    }

    // שליחת משימות אחרי שאטדאון
    @Test
    void submitAllAfterShutdownThrowsIllegalStateException() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(2);
        executor.shutdown();

        assertThrows(
                IllegalStateException.class,
                () -> executor.submitAll(Collections.singletonList(() -> {}))
        );
    }

    // בדיקה ששאטדאון סוגר את כל העובדים
    @Test
    void shutdownTerminatesAllWorkers() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(4);
        executor.submitAll(Arrays.asList(() -> {}, () -> {}, () -> {}));

        executor.shutdown();

        for (TiredThread worker : executor.getWorkers()) {
            assertFalse(worker.isAlive());
            assertEquals(Thread.State.TERMINATED, worker.getState());
        }
    }

    // בודק ששאטדאון פעמיים לא עושה צרות
    @Test
    void shutdownIsIdempotent() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(3);

        executor.shutdown();
        executor.shutdown();

        for (TiredThread worker : executor.getWorkers()) {
            assertFalse(worker.isAlive());
            assertEquals(Thread.State.TERMINATED, worker.getState());
        }
    }
}