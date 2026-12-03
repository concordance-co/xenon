import clsx from "clsx";
import { statusColorClass, statusDotClass, statusLabel } from "@/lib/status";
import type { StepStatus } from "@/types/api";

/** A status as a small mark plus its word. */
export function StatusChip({ status, label }: { status: StepStatus; label?: string }) {
  return (
    <span className={clsx("inline-flex items-center gap-1.5 text-[0.74rem] font-medium whitespace-nowrap", statusColorClass(status))}>
      <span className={clsx("w-[7px] h-[7px] rounded-full shrink-0", statusDotClass(status))} />
      {label ?? statusLabel(status)}
    </span>
  );
}

export function StatusMark({ status, className }: { status: StepStatus; className?: string }) {
  return <span className={clsx("inline-block w-[7px] h-[7px] rounded-full shrink-0", statusDotClass(status), className)} title={statusLabel(status)} />;
}
