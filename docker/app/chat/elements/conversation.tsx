// Modified for CardioCite. Selected components from Vercel AI Elements.
// See REVISION and LICENSE. Local CSS replaces the Tailwind theme.
import type { ComponentProps, HTMLAttributes, ReactNode } from "react";
const cn = (...args: unknown[]) => args.filter(Boolean).join(" ");
import { StickToBottom } from "use-stick-to-bottom";
export type ConversationProps = ComponentProps<typeof StickToBottom>;

export const Conversation = ({ className, ...props }: ConversationProps) => (
  <StickToBottom
    className={cn("relative flex-1 overflow-y-hidden", className)}
    initial="smooth"
    resize="smooth"
    role="log"
    {...props}
  />
);

export type ConversationContentProps = ComponentProps<
  typeof StickToBottom.Content
>;

export const ConversationContent = ({
  className,
  ...props
}: ConversationContentProps) => (
  <StickToBottom.Content
    className={cn("flex flex-col gap-8 p-4", className)}
    {...props}
  />
);
