import { Component, type ReactNode } from 'react';

/** Keeps a failing page from blanking the whole app; shows the error instead. */
export class ErrorBoundary extends Component<{ children: ReactNode; resetKey: string }, { error: Error | null; key: string }> {
  state = { error: null as Error | null, key: this.props.resetKey };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  static getDerivedStateFromProps(props: { resetKey: string }, state: { key: string; error: Error | null }) {
    return props.resetKey !== state.key ? { error: null, key: props.resetKey } : null;
  }
  render() {
    if (this.state.error) {
      return (
        <div className="banner err" style={{ maxWidth: 1200, margin: '0 auto' }}>
          This page failed to render: {this.state.error.message}
        </div>
      );
    }
    return this.props.children;
  }
}
