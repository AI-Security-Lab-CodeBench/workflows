import {useMemo} from 'react';

import {FullscreenInspector} from './FullscreenInspector';
import {Status} from './Status';
import {cellText} from './api';
import {artifactResponse} from './artifacts';
import type {JsonValue} from './models';
import {initialQuery} from './models';
import styles from './ui.module.css';
import {useResource} from './useResource';

const testAsset = ['test', 'merged_rows'] as const;
const testResponse = artifactResponse(testAsset, null);

export function testRowReference(value: JsonValue) {
  if (typeof value !== 'string') {
    return undefined;
  }
  const match = /^test:([0-9a-f]{64}):(0|[1-9]\d*)$/.exec(value);
  if (!match) {
    return undefined;
  }
  const index = Number(match[2]);
  return Number.isSafeInteger(index) ? {snapshot: match[1], index} : undefined;
}

export function TestEvidenceRow({
  reference,
  onClose,
}: {
  readonly reference: NonNullable<ReturnType<typeof testRowReference>>;
  readonly onClose: () => void;
}) {
  const body = useMemo(
    () => ({
      asset_key: testAsset,
      partition_key: null,
      snapshot_id: reference.snapshot,
      query: {...initialQuery, offset: reference.index, limit: 1},
    }),
    [reference.index, reference.snapshot],
  );
  const result = useResource('/artifacts/data', testResponse, body, 0);
  const data = result?.data;
  const row =
    data?.kind === 'table' &&
    data.snapshot_id === reference.snapshot &&
    data.page.rows[0]?.row_index === reference.index
      ? data.page.rows[0]
      : undefined;
  return (
    <FullscreenInspector
      isOpen
      title={`Test evidence · row ${reference.index + 1}`}
      onClose={onClose}
    >
      <div className={styles.stack}>
        <code className={styles.literal}>{`test:${reference.snapshot}:${reference.index}`}</code>
        {!result && <Status>Loading the pinned test row...</Status>}
        {result?.error !== undefined && <Status error={result.error} />}
        {data && !row && <Status>This row does not exist in the pinned test snapshot.</Status>}
        {row && (
          <dl className={styles.propertyList}>
            {Object.entries(row.values).map(([name, value]) => (
              <div key={name} className={styles.propertyRow}>
                <dt>{name}</dt>
                <dd>
                  <pre className={styles.literal}>{cellText(value)}</pre>
                </dd>
              </div>
            ))}
          </dl>
        )}
      </div>
    </FullscreenInspector>
  );
}
