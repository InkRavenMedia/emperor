import { type CSSProperties } from "react";
import { CircleHelp, PencilLine, RotateCcw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { IconButton } from "@/components/ui/icon-button";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { SelectOnlyDropdown } from "@/features/workbench/components/screen/select-only-dropdown";
import { HoverTooltip } from "@/features/workbench/components/shared/hover-tooltip";
import { type RuntimeDefaultsFieldPresentation } from "@/features/workbench/state/runtime-defaults/runtime-defaults-presentation";
import {
  INHERITED_CONFIG_VALUE,
  isPresentConfigOptionValue,
  hasInheritedSelectOption,
} from "@/lib/config";
import { cn } from "@/lib/utils";

type ConfigFieldControlDensity = "comfortable" | "compact";

const booleanOptions = [
  { value: "true", label: "On" },
  { value: "false", label: "Off" },
] as const;
const nullableBooleanOptions = [...booleanOptions, { value: "", label: "None" }] as const;

const modifiedControlClassName =
  "border-violet/55 bg-modified-field hover:border-violet/70";

const descriptionTooltipClassName =
  "bottom-[calc(100%+6px)] left-0 top-auto z-50 whitespace-normal px-2.5 py-2 text-left type-label font-medium leading-4";

const descriptionTooltipStyle = {
  width: "min(22rem, calc(100vw - 2rem))",
  maxWidth: "calc(100vw - 2rem)",
  overflowWrap: "normal",
  wordBreak: "normal",
} satisfies CSSProperties;

const descriptionButtonClassName =
  "flex h-touch w-touch shrink-0 items-center justify-center rounded-control-md border border-line-soft bg-white/[0.035] text-ink-faint transition hover:border-line hover:bg-white/[0.07] hover:text-ink focus:outline-none focus-visible:ring-2 focus-visible:ring-focus md:h-control-sm md:w-control-sm";

export function ConfigFieldOverrideIcon({ className }: { className?: string }) {
  return (
    <PencilLine
      aria-hidden
      focusable="false"
      data-config-field-override-icon=""
      className={cn("h-3.5 w-3.5 shrink-0 text-violet", className)}
    />
  );
}

function BooleanSegmentedControl({
  id,
  label,
  labelledBy,
  value,
  nullable,
  onChange,
  disabled,
  className,
}: {
  id: string;
  label: string;
  labelledBy?: string;
  value: string;
  nullable: boolean;
  onChange: (value: string) => void;
  disabled: boolean;
  className?: string;
}) {
  const options = nullable ? nullableBooleanOptions : booleanOptions;
  return (
    <SegmentedControl
      id={id}
      aria-label={labelledBy ? undefined : label}
      aria-labelledby={labelledBy}
      aria-disabled={disabled || undefined}
      className={cn(
        "grid h-touch w-full min-w-0 overflow-hidden rounded-control border border-line bg-panel-2/90 p-0 font-sans type-compact font-semibold text-ink transition-colors md:h-control-lg",
        nullable ? "grid-cols-3" : "grid-cols-2",
        disabled && "opacity-60",
        className,
      )}
    >
      {options.map((option) => {
        const isSelected = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={isSelected}
            tabIndex={isSelected ? 0 : -1}
            disabled={disabled}
            onClick={() => onChange(option.value)}
            className={cn(
              "min-w-0 border-r border-line-soft px-2 text-center transition last:border-r-0 focus:outline-none focus-visible:z-10 focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed",
              isSelected
                ? "bg-accent-soft text-violet"
                : "bg-transparent text-ink-faint hover:bg-control-active hover:text-ink",
            )}
          >
            <span className="block min-w-0 truncate">{option.label}</span>
          </button>
        );
      })}
    </SegmentedControl>
  );
}

function ConfigFieldLabelContent({
  presentation,
  labelTextId,
  isControlDisabled,
  disabledReason,
  statusBadgeClassName,
}: {
  presentation: RuntimeDefaultsFieldPresentation;
  labelTextId?: string;
  isControlDisabled: boolean;
  disabledReason?: string;
  statusBadgeClassName?: string;
}) {
  const field = presentation.schema;
  const isModified = presentation.isModified;
  const isLocked = presentation.isPresetOwned;
  const description = field.description?.trim() ?? "";
  const label = presentation.label;

  return (
    <>
      <span className="flex min-w-0 items-start justify-between gap-2">
        <span
          data-config-field-label=""
          className={cn(
            "flex min-w-0 items-start gap-1.5 type-compact font-semibold leading-5 [overflow-wrap:anywhere]",
            isModified ? "text-violet" : "text-ink",
          )}
        >
          <span id={labelTextId} className="min-w-0 [overflow-wrap:anywhere]">
            {label}
          </span>
          {description && (
            <HoverTooltip
              tooltip={description}
              className="mt-[1px] shrink-0"
              tooltipClassName={descriptionTooltipClassName}
              tooltipStyle={descriptionTooltipStyle}
            >
              {(tooltipProps) => (
                <button
                  {...tooltipProps}
                  type="button"
                  aria-label={`Show description for ${label}`}
                  className={descriptionButtonClassName}
                >
                  <CircleHelp className="h-3.5 w-3.5" aria-hidden />
                </button>
              )}
            </HoverTooltip>
          )}
          {isModified && <ConfigFieldOverrideIcon className="mt-[3px]" />}
        </span>
      </span>
      {(isLocked || isControlDisabled) && (
        <span className="flex min-w-0 flex-wrap items-center gap-1.5 text-xs font-medium text-ink-faint">
          {isLocked && (
            <Badge variant="preset" className={statusBadgeClassName}>
              preset
            </Badge>
          )}
          {isLocked && field.lockedReason && (
            <span className="min-w-0 text-xs leading-4 text-ink-dim">
              {field.lockedReason}
            </span>
          )}
          {isControlDisabled && disabledReason && (
            <span className="min-w-0 text-xs leading-4 text-ink-dim">
              {disabledReason}
            </span>
          )}
        </span>
      )}
    </>
  );
}

export function ConfigFieldValueEditor({
  presentation,
  onChange,
  onReset,
  controlId,
  controlLabel,
  resetLabel,
  resetTitle,
  density = "comfortable",
  disabled = false,
  controlLabelledBy,
  className,
}: {
  presentation: RuntimeDefaultsFieldPresentation;
  onChange: (key: string, value: string) => void;
  onReset: (key: string) => void;
  controlId: string;
  controlLabel?: string;
  controlLabelledBy?: string;
  resetLabel?: string;
  resetTitle?: string;
  density?: ConfigFieldControlDensity;
  disabled?: boolean;
  className?: string;
}) {
  const field = presentation.schema;
  const value = presentation.value;
  const choices = field.choices;
  const isModified = presentation.isModified;
  const isLocked = presentation.isPresetOwned;
  const isControlDisabled = isLocked || disabled;
  const isCompact = density === "compact";
  const showResetButton = isModified;
  const resolvedResetLabel = resetLabel ?? "Reset field override";
  const resetInsetClassName = isCompact ? "right-1" : "right-0.5";
  const resetPaddingClassName = showResetButton ? "pr-11" : undefined;
  const selectTriggerClassName = isCompact
    ? cn(
        "h-10 px-3 py-2 type-compact",
        isModified && modifiedControlClassName,
        resetPaddingClassName,
      )
    : cn(isModified && modifiedControlClassName, resetPaddingClassName);
  const inputClassName = cn(
    isCompact ? "h-10 px-3 py-2 type-compact" : undefined,
    isModified && modifiedControlClassName,
    resetPaddingClassName,
  );

  return (
    <div
      className={cn(
        "relative grid min-w-0 items-center",
        isCompact ? "mt-1" : "mt-2",
        className,
      )}
    >
      {field.gateState?.fixed ? (
        <output
          id={controlId}
          aria-label={controlLabel ?? presentation.label}
          className={cn("rounded-control border border-line px-3 py-2 text-sm text-ink-dim", resetPaddingClassName)}
        >
          {field.gateState.fixed}
        </output>
      ) : field.type === "bool" ? (
        <BooleanSegmentedControl
          id={controlId}
          label={controlLabel ?? presentation.label}
          labelledBy={controlLabelledBy}
          value={
            field.nullable && !isPresentConfigOptionValue(value)
              ? ""
              : String(presentation.isEnabledValue)
          }
          nullable={field.nullable}
          disabled={isControlDisabled}
          onChange={(nextValue) => onChange(field.key, nextValue)}
          className={cn(isModified && modifiedControlClassName, resetPaddingClassName)}
        />
      ) : choices.length > 0 ? (
        <SelectOnlyDropdown
          id={controlId}
          label={controlLabel ?? presentation.label}
          value={value}
          options={presentation.selectOptions}
          disabled={isControlDisabled}
          onChange={(nextValue) => {
            if (
              nextValue === INHERITED_CONFIG_VALUE &&
              hasInheritedSelectOption(field)
            ) {
              onReset(field.key);
            } else {
              onChange(field.key, nextValue);
            }
          }}
          placeholder="None"
          triggerClassName={selectTriggerClassName}
        />
      ) : field.type === "int" || field.type === "float" ? (
        <Input
          id={controlId}
          name={field.key}
          aria-label={controlLabelledBy ? undefined : controlLabel}
          aria-labelledby={controlLabelledBy}
          type="text"
          inputMode={field.type === "float" ? "decimal" : "numeric"}
          autoComplete="off"
          placeholder={field.type === "float" ? "e.g. 0.1…" : "e.g. 128…"}
          value={value}
          disabled={isControlDisabled}
          onChange={(event) => onChange(field.key, event.target.value)}
          className={inputClassName}
        />
      ) : (
        <Input
          id={controlId}
          name={field.key}
          aria-label={controlLabelledBy ? undefined : controlLabel}
          aria-labelledby={controlLabelledBy}
          autoComplete="off"
          placeholder={field.type === "json" ? '{"type":"…"}' : undefined}
          value={value}
          disabled={isControlDisabled}
          onChange={(event) => onChange(field.key, event.target.value)}
          className={inputClassName}
        />
      )}
      {field.gateState?.summary && (
        <p className="mt-1 text-xs leading-5 text-ink-dim">{field.gateState.summary}</p>
      )}
      {field.gateState?.conflicts?.map((conflict) => (
        <div role="alert" key={conflict.key} className="mt-1 break-words text-xs leading-5 text-amber">
          Gate conflict with {conflict.key} = {conflict.value || "None"}.{" "}
          {conflict.locked ? "This preset fixes the setting." : (
            <button type="button" className="underline" onClick={() => onReset(conflict.key)}>
              Clear {conflict.key}
            </button>
          )}
        </div>
      ))}
      {showResetButton && (
        <IconButton
          label={resolvedResetLabel}
          title={resetTitle ?? resolvedResetLabel}
          size="sm"
          variant="edge"
          disabled={isLocked || (disabled && !field.preserveExplicit)}
          onClick={() => onReset(field.key)}
          icon={<RotateCcw className="h-3.5 w-3.5" aria-hidden />}
          className={cn(
            "absolute z-40 rounded-control-md border-line bg-white/[0.055] text-ink-faint shadow-card-subtle hover:bg-white/[0.09] hover:text-ink",
            field.gateState ? "top-1" : "top-1/2 -translate-y-1/2",
            resetInsetClassName,
          )}
        />
      )}
    </div>
  );
}

export function ConfigFieldControl({
  presentation,
  onChange,
  onReset,
  density = "comfortable",
  idPrefix = "field",
  disabled = false,
  disabledReason,
}: {
  presentation: RuntimeDefaultsFieldPresentation;
  onChange: (key: string, value: string) => void;
  onReset: (key: string) => void;
  density?: ConfigFieldControlDensity;
  idPrefix?: string;
  disabled?: boolean;
  disabledReason?: string;
}) {
  const field = presentation.schema;
  const id = `${idPrefix}-${field.key}`;
  const labelTextId = `${id}-label-text`;
  const isLocked = presentation.isPresetOwned;
  const isControlDisabled = disabled && !isLocked;
  const isCompact = density === "compact";
  const statusBadgeClassName = isCompact ? "px-1 py-0.5 text-xs" : undefined;
  const label = presentation.label;

  return (
    <div
      className={cn(
        "grid w-full transition [content-visibility:auto] [contain-intrinsic-size:80px]",
        isCompact ? "gap-1.5 py-1.5" : "gap-2 py-1.5",
        isLocked &&
          "rounded-control border-l-2 border-amber/55 bg-amber/[0.055] pl-2 pr-2 shadow-control-warning",
        isControlDisabled &&
          "rounded-control border-l-2 border-line bg-white/[0.025] pl-2 pr-2 opacity-65",
      )}
    >
      <div className={cn("grid", isCompact ? "gap-1" : "gap-1.5")}>
        <ConfigFieldLabelContent
          presentation={presentation}
          labelTextId={labelTextId}
          isControlDisabled={isControlDisabled}
          disabledReason={disabledReason}
          statusBadgeClassName={statusBadgeClassName}
        />
      </div>
      <ConfigFieldValueEditor
        presentation={presentation}
        onChange={onChange}
        onReset={onReset}
        controlId={id}
        controlLabelledBy={
          field.type === "bool" || field.choices.length === 0
            ? labelTextId
            : undefined
        }
        controlLabel={label}
        density={density}
        disabled={disabled}
        resetTitle={`Reset ${label}`}
      />
    </div>
  );
}
